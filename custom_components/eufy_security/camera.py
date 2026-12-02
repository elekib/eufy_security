from __future__ import annotations

import asyncio
import contextlib
import logging
import time
import traceback

from haffmpeg.camera import CameraMjpeg
from haffmpeg.tools import ImageFrame
from base64 import b64decode
from homeassistant.components import ffmpeg
from homeassistant.components.camera import Camera, CameraEntityFeature
from homeassistant.components.ffmpeg import DATA_FFMPEG
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers import entity_platform
from homeassistant.helpers.aiohttp_client import async_aiohttp_proxy_stream
from homeassistant.helpers.entity_platform import AddEntitiesCallback

from .const import COORDINATOR, DOMAIN, Schema
from .coordinator import EufySecurityDataUpdateCoordinator
from .entity import EufySecurityEntity
from .eufy_security_api.camera import (
    STREAM_SLEEP_SECONDS,
    STREAM_TIMEOUT_SECONDS,
    StreamProvider,
    StreamStatus,
)
from .eufy_security_api.exceptions import FailedCommandException
from .eufy_security_api.metadata import Metadata
from .eufy_security_api.util import wait_for_value_to_equal

_LOGGER: logging.Logger = logging.getLogger(__package__)

# minimum time between two automatic still refreshes of one camera (one short P2P stream each)
STILL_REFRESH_COOLDOWN_SECONDS = 300
# how long to wait for a real event picture after motion before falling back to a stream frame
STILL_REFRESH_WAIT_SECONDS = 15


async def async_setup_entry(hass: HomeAssistant, config_entry: ConfigEntry, async_add_entities: AddEntitiesCallback) -> None:
    """Setup camera entities."""
    coordinator: EufySecurityDataUpdateCoordinator = hass.data[DOMAIN][COORDINATOR]
    product_properties = []
    for product in coordinator.devices.values():
        if product.is_camera is True:
            product_properties.append(Metadata.parse(product, {"name": "camera", "label": "Camera"}))

    entities = [EufySecurityCamera(coordinator, metadata) for metadata in product_properties]
    async_add_entities(entities)

    # register entity level services
    platform = entity_platform.async_get_current_platform()
    platform.async_register_entity_service("generate_image", {}, "_generate_image")
    platform.async_register_entity_service("refresh_still", {}, "_refresh_still")
    platform.async_register_entity_service("start_p2p_livestream", {}, "_start_livestream")
    platform.async_register_entity_service("stop_p2p_livestream", {}, "_stop_livestream")
    platform.async_register_entity_service("start_rtsp_livestream", {}, "_start_rtsp_livestream")
    platform.async_register_entity_service("stop_rtsp_livestream", {}, "_stop_rtsp_livestream")
    platform.async_register_entity_service("ptz", Schema.PTZ_SERVICE_SCHEMA.value, "_async_ptz")
    platform.async_register_entity_service("ptz_up", {}, "_async_ptz_up")
    platform.async_register_entity_service("ptz_down", {}, "_async_ptz_down")
    platform.async_register_entity_service("ptz_left", {}, "_async_ptz_left")
    platform.async_register_entity_service("ptz_right", {}, "_async_ptz_right")
    platform.async_register_entity_service("ptz_360", {}, "_async_ptz_360")
    platform.async_register_entity_service("preset_position", Schema.PRESET_POSITION_SERVICE_SCHEMA.value, "_async_preset_position")
    platform.async_register_entity_service("save_preset_position", Schema.PRESET_POSITION_SERVICE_SCHEMA.value, "_async_save_preset_position")
    platform.async_register_entity_service("delete_preset_position", Schema.PRESET_POSITION_SERVICE_SCHEMA.value, "_async_delete_preset_position")
    platform.async_register_entity_service("calibrate", {}, "_async_calibrate")

    platform.async_register_entity_service("trigger_camera_alarm_with_duration", Schema.TRIGGER_ALARM_SERVICE_SCHEMA.value, "_async_alarm_trigger")
    platform.async_register_entity_service("reset_alarm", {}, "_async_reset_alarm")
    platform.async_register_entity_service("quick_response", Schema.QUICK_RESPONSE_SERVICE_SCHEMA.value, "_async_quick_response")
    platform.async_register_entity_service("snooze", Schema.SNOOZE.value, "_snooze")


class EufySecurityCamera(Camera, EufySecurityEntity):
    """Base camera entity for integration"""

    def __init__(self, coordinator: EufySecurityDataUpdateCoordinator, metadata: Metadata) -> None:
        Camera.__init__(self)
        EufySecurityEntity.__init__(self, coordinator, metadata)
        self._attr_supported_features = CameraEntityFeature.STREAM
        self._attr_name = f"{self.product.name}"

        # camera image
        self._last_url = None
        self._last_image = None
        if self.product.picture_base64 is not None:
            self._last_image = self.product.picture_bytes
        self._last_picture_updated = self.product.image_last_updated

        # still refresh from a short stream, for cameras that never deliver an event picture
        self._still_refresh_task: asyncio.Task | None = None
        self._last_still_refresh: float = 0.0

        # ffmpeg entities
        self.ffmpeg = self.coordinator.hass.data[DATA_FFMPEG]

    async def stream_source(self) -> str:
        if self.is_streaming is False:
            return None
        if self.product.stream_provider == StreamProvider.P2P:
            # go2rtc's RTSP server answers 404 until this start's push reaches it; past the bound the source is returned anyway
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self.product.p2p_streamer.wait_until_ready(), STREAM_TIMEOUT_SECONDS)
            if self.is_streaming is False or self.product.stop_requested is True:
                return None
        return self.product.stream_url

    async def handle_async_mjpeg_stream(self, request):
        """this is probabaly triggered by user request, turn on"""
        stream_source = await self.stream_source()
        if stream_source is None:
            return await super().handle_async_mjpeg_stream(request)
        stream = CameraMjpeg(self.ffmpeg.binary)
        await stream.open_camera(stream_source)
        try:
            return await async_aiohttp_proxy_stream(
                self.hass,
                request,
                await stream.get_reader(),
                self.ffmpeg.ffmpeg_stream_content_type,
            )
        finally:
            await stream.close()

    async def async_create_stream(self):
        if self.coordinator.config.no_stream_in_hass is True:
            return None
        return await super().async_create_stream()

    async def _start_hass_streaming(self):
        await wait_for_value_to_equal(self.product.__dict__, "stream_status", StreamStatus.STREAMING)
        await self._stop_hass_streaming()
        await self.async_create_stream()
        if self.stream is not None:
            await self.stream.start()
        await self.async_camera_image()

    async def _stop_hass_streaming(self):
        stream, self.stream = self.stream, None
        if stream is not None:
            await stream.stop()

    def _p2p_stream_ended(self) -> bool:
        # stopped with no restart coming (a user stop, another camera's start on the station, a failed auto-restart);
        # an auto-restart also passes through IDLE and keeps the HA stream, which picks the restarted push up
        return self.stream is not None and self.product.stream_status == StreamStatus.IDLE and self.product.stop_requested is True

    @callback
    def _handle_coordinator_update(self) -> None:
        if self._p2p_stream_ended() is True:
            # a stop below this entity (another camera's start) leaves the HA stream retrying the go2rtc source
            self.hass.async_create_task(self._stop_ended_hass_stream())
        if self._needs_still_refresh() is True:
            self._still_refresh_task = self.hass.async_create_task(self._refresh_still_from_stream(wait_for_event_picture=True))
        super()._handle_coordinator_update()

    def _needs_still_refresh(self) -> bool:
        # Some cameras (e.g. T8424 floodlight) report motion but never deliver an event picture, so their
        # still stays empty or stale. For those only, grab one frame from a short P2P stream on motion.
        if self.product.image_last_updated is not None or self.is_streaming is True:
            return False
        properties = self.product.properties or {}
        if properties.get("motionDetected") is not True and properties.get("personDetected") is not True:
            return False
        if self._still_refresh_task is not None and not self._still_refresh_task.done():
            return False
        return time.monotonic() - self._last_still_refresh >= STILL_REFRESH_COOLDOWN_SECONDS

    async def _refresh_still_from_stream(self, wait_for_event_picture: bool = False) -> None:
        """start a short P2P stream, keep one frame as the still image, stop the stream again"""
        self._last_still_refresh = time.monotonic()
        if wait_for_event_picture is True:
            # image_last_updated is None for every camera until its first event picture after a restart,
            # so give the event picture time to arrive and only stream when it really does not come
            await asyncio.sleep(STILL_REFRESH_WAIT_SECONDS)
            if self.product.image_last_updated is not None:
                _LOGGER.debug(f"refresh_still_from_stream - event picture arrived, skip - {self.product.serial_no}")
                return
        if self.is_streaming is True:
            # a user or another caller is streaming already; the still follows that stream
            await self.async_camera_image()
            return
        _LOGGER.debug(f"refresh_still_from_stream - start - {self.product.serial_no}")
        try:
            await self._start_livestream()  # waits for the stream and grabs a frame into _last_image
        except Exception as ex:  # pylint: disable=broad-except
            _LOGGER.debug(f"refresh_still_from_stream - start failed - {self.product.serial_no} - {ex}")
        finally:
            with contextlib.suppress(Exception):
                await self._stop_livestream()
        _LOGGER.debug(f"refresh_still_from_stream - done - {self.product.serial_no} - has image {self._last_image is not None}")

    async def _stop_ended_hass_stream(self):
        if self._p2p_stream_ended() is True:
            await self._stop_hass_streaming()

    @property
    def is_streaming(self) -> bool:
        """Return true if the device is recording."""
        return self.product.stream_status == StreamStatus.STREAMING

    @property
    def available(self) -> bool:
        return True

    @property
    def extra_state_attributes(self):
        return {"stream_debug": self.product.stream_debug}

    async def _get_image_from_stream_url(self, width, height):
        while True:
            result = await ffmpeg.async_get_image(self.hass, await self.stream_source(), width=width, height=height)
            if result:
                _LOGGER.debug(f"_get_image_from_stream_url - received {len(result)}")
                return result
            _LOGGER.debug(f"_get_image_from_stream_url - is_empty {result!r}")
            await asyncio.sleep(STREAM_SLEEP_SECONDS)

    async def async_camera_image(self, width: int | None = None, height: int | None = None) -> bytes | None:
        _LOGGER.debug(f"image 1 - {self.is_streaming} - {self.stream}")
        if self.is_streaming is True:
            with contextlib.suppress(asyncio.TimeoutError):
                self._last_image = await asyncio.wait_for(self._get_image_from_stream_url(width, height), STREAM_TIMEOUT_SECONDS)
            _LOGGER.debug(f"image 2 - is_empty {self._last_image is None}")
        elif self.product.picture_base64 is not None and self.product.image_last_updated != self._last_picture_updated:
            # not streaming: pick up a newer event picture (mirrors image.py) instead of
            # serving whatever picture existed when the entity was created
            self._last_image = self.product.picture_bytes
            self._last_picture_updated = self.product.image_last_updated

        _LOGGER.debug(f"async_camera_image 5 - is_empty {self._last_image is None}")
        if self._last_image is not None:
            _LOGGER.debug(f"async_camera_image 6 - {len(self._last_image)}")
        return self._last_image

    async def _start_livestream(self) -> None:
        """start byte based livestream on camera"""
        try:
            result = await self.product.start_livestream()
        except FailedCommandException as error:
            # The driver can still hold a running stream while stream_status reads
            # idle, and a fresh start then fails with "already running". The stream
            # we asked for exists, so restart it to re-sync the status instead of
            # failing the service call.
            if error.error_code != "device_livestream_already_running":
                raise
            with contextlib.suppress(FailedCommandException):
                await self.product.stop_livestream()
            result = await self.product.start_livestream()
        if result is False:
            await self._stop_livestream()
        else:
            await self._start_hass_streaming()
        self.async_write_ha_state()

    async def _stop_livestream(self) -> None:
        """stop byte based livestream on camera"""
        await self._stop_hass_streaming()
        try:
            await self.product.stop_livestream()
        except FailedCommandException as error:
            # Stopping a stream that has already ended is the state we wanted.
            if error.error_code != "device_livestream_not_running":
                raise
        self.async_write_ha_state()

    async def _start_rtsp_livestream(self) -> None:
        """start rtsp based livestream on camera"""
        if await self.product.start_rtsp_livestream() is False:
            await self._stop_rtsp_livestream()
        else:
            await self._start_hass_streaming()
        self.async_write_ha_state()

    async def _stop_rtsp_livestream(self) -> None:
        """stop rtsp based livestream on camera"""
        await self._stop_hass_streaming()
        await self.product.stop_rtsp_livestream()
        self.async_write_ha_state()

    async def _async_alarm_trigger(self, duration: int = 10):
        """trigger alarm for a duration on camera"""
        await self.product.trigger_alarm(duration)

    async def _async_reset_alarm(self) -> None:
        """reset ongoing alarm"""
        await self.product.reset_alarm()

    async def async_turn_on(self) -> None:
        """Turn off camera."""
        if self.product.stream_provider == StreamProvider.RTSP:
            await self._start_rtsp_livestream()
        else:
            await self._start_livestream()

    async def async_turn_off(self) -> None:
        """Turn off camera."""
        if self.product.stream_provider == StreamProvider.RTSP:
            await self._stop_rtsp_livestream()
        else:
            await self._stop_livestream()

    async def _async_ptz(self, direction: str) -> None:
        await self.product.ptz(direction)

    async def _async_ptz_up(self) -> None:
        await self.product.ptz_up()

    async def _async_ptz_down(self) -> None:
        await self.product.ptz_down()

    async def _async_ptz_left(self) -> None:
        await self.product.ptz_left()

    async def _async_ptz_right(self) -> None:
        await self.product.ptz_right()

    async def _async_ptz_360(self) -> None:
        await self.product.ptz_360()

    async def _async_preset_position(self, position: int) -> None:
        await self.product.preset_position(position)

    async def _async_save_preset_position(self, position: int) -> None:
        await self.product.save_preset_position(position)

    async def _async_delete_preset_position(self, position: int) -> None:
        await self.product.delete_preset_position(position)

    async def _async_calibrate(self) -> None:
        await self.product.calibrate()

    async def _generate_image(self) -> None:
        await self.async_camera_image()

    async def _refresh_still(self) -> None:
        """service: refresh the still image from a short P2P stream, now"""
        await self._refresh_still_from_stream()

    async def _async_quick_response(self, voice_id: int) -> None:
        await self.product.quick_response(voice_id)

    async def _snooze(self, snooze_time: int, snooze_chime: bool, snooze_motion: bool, snooze_homebase: bool) -> None:
        await self.product.snooze(snooze_time, snooze_chime, snooze_motion, snooze_homebase)
