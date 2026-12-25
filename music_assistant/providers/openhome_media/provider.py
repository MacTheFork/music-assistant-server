"""Linn/OpenHome Media Player Provider."""

from __future__ import annotations

import asyncio
import logging
import time
from hashlib import shake_128
from typing import TYPE_CHECKING

from async_upnp_client.aiohttp import AiohttpSessionRequester
from async_upnp_client.client_factory import UpnpFactory
from music_assistant_models.config_entries import ProviderConfig
from music_assistant_models.enums import EventType, ProviderFeature
from music_assistant_models.event import MassEvent
from music_assistant_models.player import DeviceInfo, Player
from music_assistant_models.provider import ProviderManifest

from music_assistant.helpers.json import SerializableType
from music_assistant.mass import MusicAssistant
from music_assistant.models.player_provider import PlayerProvider
from music_assistant.providers.openhome_media.constants import CALLBACK_PATH
from music_assistant.providers.openhome_media.helpers import OpenHomeNotifyServer
from music_assistant.providers.openhome_media.player import OpenHomePlayer

if TYPE_CHECKING:
    from async_upnp_client.utils import CaseInsensitiveDict
    from music_assistant_models.config_entries import ConfigEntry


class OpenHomePlayerProvider(PlayerProvider):
    """Linn/OpenHome Media Player provider."""

    _ignored_udns: set[str]

    lock: asyncio.Lock
    upnp_factory: UpnpFactory
    notify_server: OpenHomeNotifyServer
    requester: AiohttpSessionRequester

    udn_protocol_id_map: dict[
        str, str
    ] = {}  # holds lookup table for udn to local player id

    def __init__(
        self,
        mass: MusicAssistant,
        manifest: ProviderManifest,
        config: ProviderConfig,
        supported_features: set[ProviderFeature] | None = None,
    ):
        super().__init__(mass, manifest, config, supported_features)

    # troubleshooting OpenHome Media
    # logging.getLogger("async_upnp_client").setLevel(logging.DEBUG)

    async def get_config_entries(self) -> tuple[ConfigEntry, ...]:
        """Return Config entries to configure this provider."""
        return ()

    async def handle_async_init(self) -> None:
        """Handle async initialization of the provider."""
        self.lock = asyncio.Lock()
        self._ignored_udns = set()
        self.requester = AiohttpSessionRequester(
            session=self.mass.http_session_no_ssl, timeout=30, with_sleep=True
        )
        self.upnp_factory = UpnpFactory(requester=self.requester, non_strict=True)
        self.notify_server = OpenHomeNotifyServer(
            requester=self.requester, mass=self.mass
        )

        self._unsubscribe = self.mass.subscribe(
            self._handle_mass_event, EventType.QUEUE_TIME_UPDATED
        )

    async def _handle_mass_event(self, event: MassEvent) -> None:
        self.logger.debug("handle_mass_event: %s", event)

    async def unload(self, is_removed: bool = False) -> None:
        """Handle unload/close of the provider."""
        self.mass.streams.unregister_dynamic_route(
            path=f"{CALLBACK_PATH}", method="NOTIFY"
        )
        self._ignored_udns = set()

    async def get_diagnostics(self) -> dict[str, SerializableType]:
        """Return diagnostics info for this provider to include in diagnostics reports."""
        now = time.time()
        devices: list[SerializableType] = [
            {
                "model": player.device_info.model,
                "manufacturer": player.device_info.manufacturer,
                "available": player.available,
                "eventing": not player.force_poll,
                "last_seen_age_sec": round(now - player.last_seen),
            }
            for player in self.players
            if isinstance(player, OpenHomePlayer)
        ]
        return {
            "ignored_devices": len(self._ignored_udns),
            "devices": devices,
        }

    async def on_upnp_service_discovered(
        self, search_target: str, discovery_info: CaseInsensitiveDict
    ) -> None:
        """Handle SSDP discovery callbacks."""
        del search_target
        ssdp_st: str | None = discovery_info.get("st", discovery_info.get("nt"))
        # if not ssdp_st or "Product" not in ssdp_st:
        if not ssdp_st:
            return

        ssdp_usn: str | None = discovery_info.get("usn")
        if not ssdp_usn:
            return
        if not (
            ("urn:linn-co-uk:device:Source:1" in ssdp_usn)
            or ("urn:av-openhome-org:device:Source:1" in ssdp_usn)
        ):
            # TODO handle pre-amp sub-devices for Volume control
            # "urn:linn-co-uk:device:Preamp:1"
            return

        ssdp_udn: str | None = discovery_info.get("_udn")
        if not ssdp_udn and ssdp_usn.startswith("uuid:"):
            ssdp_udn = ssdp_usn.split("::")[0]
        if not ssdp_udn:
            return

        description_url: str | None = discovery_info.get("location")
        if not description_url:
            return

        await self._device_discovered(ssdp_udn, description_url)

    def get_protocol_id(self, udn: str) -> str:
        """
        Generate a protocol id, deterministically derived from udn, for a new openhome media player.

        While hash collisions are possible, they are very unlikely.
        """
        # self.logger.debug("get_player_id: %s", udn)

        # lookup protocol_id by udn so hash need only be calculated once
        if udn in self.udn_protocol_id_map:
            # self.logger.debug("Existing player_id: %s %s", udn, self.udn_player_id_map[udn])
            return self.udn_protocol_id_map[udn]

        hash_id = shake_128(
            udn.removeprefix("uuid:").encode("utf-8"), usedforsecurity=False
        ).hexdigest(6)
        protocol_id = f"ohm{hash_id}"
        self.udn_protocol_id_map[udn] = protocol_id
        # self.logger.debug("New player_id: %s %s", udn, self.udn_player_id_map[udn])
        return protocol_id

    async def _device_discovered(self, udn: str, description_url: str) -> None:
        """Handle discovered Linn/OpenHome Media player."""
        self.logger.debug("_DEVICE_DISCOVERED: %s", udn)
        # self.logger.debug("_DEVICE_DISCOVERED: udn_player_id_map %s", self.udn_player_id_map)

        async with self.lock:
            # skip devices that we've already determined should be ignored
            if udn in self._ignored_udns:
                self.logger.debug("Ignoring device with udn: %s", udn)
                return

            # given the variations in udn format for open home devices
            # generate a fixed length hash as protocol_id for cosmetic consistency
            protocol_id: str = self.get_protocol_id(udn)
            # self.logger.debug("player_id discovered: %s %s", udn, player_id)

            if openhome_player := self.get_protocol(protocol_id):  # use protocol_id instead of udn
                # existing player
                # TODO maybe check that subscription is still actually working and device state is aligned with MA
                assert isinstance(openhome_player, OpenHomePlayer)  # type checking - not None
                self.logger.debug("_DEVICE_DISCOVERED: Existing Player: %s", protocol_id)
                if (openhome_player.description_url == description_url
                    and openhome_player.available
                ):
                    # check and fix subscriptions
                    self.logger.debug("_DEVICE_DISCOVERED: subscriptions: %s", len(openhome_player.profile._subscriptions))
                    if len(openhome_player.profile._subscriptions) < len(openhome_player.profile._SERVICE_TYPES):
                        self.logger.debug("_DEVICE_DISCOVERED: too few subscriptions - resubscribing")
                        for sid in openhome_player.profile._subscriptions:
                            service = openhome_player.profile._event_handler.service_for_sid(sid)
                            self.logger.debug("_DEVICE_DISCOVERED: %s %s", sid, service.service_type if service else "unknown")
                        self.mass.create_task(
                            target=openhome_player._resubscribe_all(),
                            task_id=f"ohm_resubscribe_all_{openhome_player.protocol_id}",
                            abort_existing=True,
                            eager_start=True,
                        )
                        return
                # update description url to newly discovered one

            else:
                self.logger.debug("_DEVICE_DISCOVERED: New Player: %s", protocol_id)
                # new player detected, set up our OpenHomePlayer wrapper

                # conf_key = f"{CONF_PLAYERS}/{protocol_id}/enabled"
                # enabled = self.mass.config.get(conf_key, True)

                # ignore disabled players
                if not self.mass.players.wants_protocol(protocol_id):
                    self.logger.debug("Ignoring disabled player: %s", udn)
                    return

                openhome_player = OpenHomePlayer(
                    provider=self,
                    protocol_id=protocol_id,
                    description_url=description_url,
                    device=None,
                )
                # will be updated later when device connects
                openhome_player._attr_device_info = DeviceInfo(
                    model="unknown",
                    manufacturer="unknown",
                )

                # Setup will return False if the device should be ignored (e.g., passive speaker)
                if not await openhome_player.setup():
                    self.logger.debug("Setup failed for %s", udn)
                    self._ignored_udns.add(udn)
