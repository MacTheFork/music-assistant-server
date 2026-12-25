"""Constants for the Linn / OpenHome Media Provider."""

from music_assistant_models.config_entries import ConfigEntry, ConfigValueOption
from music_assistant_models.enums import ConfigEntryType

CALLBACK_PATH: str = "/notify_ohm"  # avoid colliding with DLNA default

RADIO: str = "Radio"
PLAYLIST: str = "Playlist"
EXTERNAL: str = "External"

radio_option = ConfigValueOption(
    RADIO,
    title="Radio",
    description="Play media by streaming to the player's Radio source",
)

playlist_option = ConfigValueOption(
    PLAYLIST,
    title="Playlist",
    description="Play media by temporarily adding tracks to the player's Playlist source",
)

select_device_options: list[ConfigValueOption] = [
    radio_option,
    playlist_option,
]
CONF_SELECT_DEVICE_SOURCE_KEY = "select_device_source"
CONF_SELECT_DEVICE_SOURCE = ConfigEntry(
    key=CONF_SELECT_DEVICE_SOURCE_KEY,
    type=ConfigEntryType.STRING,
    options=select_device_options,
    label="Playback service mode",
    advanced=True,
    description="Radio mode (if available) will use the Radio service. This will not alter the player's Playlist but will only play gapless when in Continuous (queue flow) mode."
    "\nPlaylist mode will use the player's Playlist service and will temporarily add tracks to it.",
    requires_reload=True,
)

PLAYER_CONFIG_ENTRIES: list[ConfigEntry | str] = [
    CONF_SELECT_DEVICE_SOURCE,
]
