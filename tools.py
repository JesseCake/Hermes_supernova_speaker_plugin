"""``end_conversation``: lets the model hang up a satellite session (Supernova's hangup tool)."""

from __future__ import annotations

import json
import logging
import weakref
from typing import Any, Optional

logger = logging.getLogger(__name__)

PLATFORM = "supernova_satellite"
TOOLSET = "supernova_satellite"

# Live adapters in this process; the tool finds the satellite through them.
ADAPTERS: "weakref.WeakSet[Any]" = weakref.WeakSet()

_DESCRIPTION = (
    "Hang up the smart speaker. Use it when the request is resolved or the user says goodbye, "
    "'that's all', 'thanks' and so on. Say a brief goodbye in your reply text and call this tool in "
    "the same turn: the reply is spoken first, then the speaker closes. Saying you'll hang up "
    "without calling it leaves the speaker open. Don't call it right after asking the user a "
    "question: if your reply ends with a question, the user needs to answer it, so leave the "
    "speaker open. It takes no arguments: call it with an empty argument object.")


def end_conversation(args: dict | None = None, **_: Any) -> str:
    """No arguments; anything the model sends anyway is ignored."""
    from gateway.session_context import get_session_env

    platform = get_session_env("HERMES_SESSION_PLATFORM", "")
    chat_id = get_session_env("HERMES_SESSION_CHAT_ID", "")
    if platform != PLATFORM or not chat_id:
        return json.dumps({"success": False, "error": "Only available in a smart speaker conversation."})
    for adapter in list(ADAPTERS):
        if adapter.request_end(chat_id):
            # Hermes asks the model for one more message after every tool call. The reply written
            # before this call has already been spoken, so that message must be the silence marker,
            # or the user hears (and the chat log shows) the answer twice.
            return json.dumps({"success": True,
                               "note": "Hung up. Your reply has already been spoken to the user and the "
                                       "speaker is closing. End your turn now by replying with exactly "
                                       "NO_REPLY. Do not repeat, rephrase or add anything."})
    return json.dumps({"success": False, "error": "That speaker is no longer connected."})


def hangup_written_as_text(response_text: str = "", platform: str = "", **_: Any) -> Optional[str]:
    """``transform_llm_output``: the model wrote the call as text (``...<end_conversation>``) instead
    of calling the tool. Hang up anyway, and return the reply without it: the rewrite is what Hermes
    stores, so later turns don't see (and copy) the text form."""
    from .guard import ends_with_question
    from .spoken import has_text_hangup, strip_text_hangup

    if str(platform or "") != PLATFORM or not has_text_hangup(response_text or ""):
        return None
    cleaned = strip_text_hangup(response_text)
    if not ends_with_question(cleaned):
        from gateway.session_context import get_session_env

        chat_id = get_session_env("HERMES_SESSION_CHAT_ID", "")
        if chat_id and any(adapter.request_end(chat_id) for adapter in list(ADAPTERS)):
            logger.info("satellite %s: end_conversation written as text; hanging up", chat_id)
        else:
            logger.warning("end_conversation written as text, but no live speaker session to hang up")
    return cleaned or "Goodbye."


def register_tools(ctx) -> None:
    ctx.register_tool(
        name="end_conversation", toolset=TOOLSET, handler=end_conversation,
        description=_DESCRIPTION, emoji="\U0001f4de",
        schema={"name": "end_conversation", "description": _DESCRIPTION,
                "parameters": {"type": "object", "properties": {}, "required": [],
                               "additionalProperties": False}},
        default_platforms=(PLATFORM,))
