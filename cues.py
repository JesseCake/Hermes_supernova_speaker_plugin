"""Short spoken cues while tools run ("Searching.", "Checking my notes."), instead of silence or the
tool's wordy output. Hermes calls the ``on_tool_start`` hook for every tool; the cue is picked by tool
name first, then by the tool's toolset, and each cue is said at most once per turn.

Override or add cues under ``platforms.supernova_satellite.extra.tool_cues`` (a mapping from a tool
or toolset name to a phrase; "" silences it), or turn them off with ``tool_cues: false``.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)

# Tool names win over toolsets. Anything not listed (clarify, todo, end_conversation...) is silent.
DEFAULT_CUES: dict[str, str] = {
    # toolsets
    "web": "Searching.",
    "x_search": "Searching.",
    "browser": "Checking online.",
    "session_search": "Checking my notes.",
    "memory": "Checking my notes.",
    "cronjob": "Setting that up.",
    "terminal": "Working on it.",
    "code_execution": "Working on it.",
    "file": "Working on it.",
    "delegation": "Working on it.",
    "image_gen": "Making that now.",
    "video_gen": "Making that now.",
    "vision": "Having a look.",
    # tools
    "web_extract": "Reading that page.",
}


def build_cues(extra: dict) -> Optional[dict[str, str]]:
    """Cue table from the platform ``extra`` block; None when cues are switched off."""
    setting = extra.get("tool_cues", True)
    if setting is False or str(setting).strip().lower() in ("false", "off", "no", "0"):
        return None
    cues = dict(DEFAULT_CUES)
    if isinstance(setting, dict):
        cues.update({str(k): str(v or "") for k, v in setting.items()})
    return cues


def toolset_of(tool_name: str) -> str:
    try:
        from tools.registry import registry

        entry = registry.get_entry(tool_name)
        return str(getattr(entry, "toolset", "") or "") if entry is not None else ""
    except Exception:
        return ""


def cue_for(cues: dict[str, str], tool_name: str) -> str:
    if tool_name in cues:
        return cues[tool_name]
    return cues.get(toolset_of(tool_name), "")


def on_tool_start(tool_name: str = "", **_: Any) -> None:
    """``on_tool_start`` observer (agent thread): hand the cue to the speaker's adapter."""
    try:
        from gateway.session_context import get_session_env

        from .tools import ADAPTERS, PLATFORM

        if get_session_env("HERMES_SESSION_PLATFORM", "") != PLATFORM:
            return
        chat_id = get_session_env("HERMES_SESSION_CHAT_ID", "")
        for adapter in list(ADAPTERS):
            if adapter.tool_cue(chat_id, tool_name):
                return
    except Exception:
        logger.debug("tool cue failed", exc_info=True)
