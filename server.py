"""Satellite TCP server: endpoint registry, turn-taking and frame I/O.

This module knows nothing about Hermes. It owns the protocol state machine that Supernova's
``SpeakerRemoteInterface`` implemented, and calls out to a ``SatelliteHooks`` object for the
parts that belong to the agent: speech synthesis, transcription, dispatching a turn and
cancelling one. ``adapter.py`` provides the Hermes implementation; tests provide fakes.

Per-endpoint lifecycle (unchanged from Supernova, so existing satellites work as they are):

    HELO            -> registered, idle
    WAKE            -> new session: greeting (or announcement), then RDY0
    MIC1            -> mic open: audio gate opens, idle timer armed
    AUD0 + silence  -> THNK, transcribe, dispatch the turn
    turn finished   -> RDY0 (or CLOS if the agent ended the conversation)
    INT0            -> drop queued speech, cancel the turn
    BYE0            -> drop queued speech, cancel the turn, CLOS
    idle timeout    -> CLOS
    TCP disconnect  -> unregistered

All outbound frames for an endpoint go through one ordered queue drained by a writer task.
Producers never wait on the socket, so a slow speaker (the Atom Echo reads at playback speed)
can't stall the agent, and a barge-in can discard speech that hasn't been sent yet.
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import ipaddress
import logging
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional, Protocol

import numpy as np

from . import protocol as P
from .audio import pcm_to_float
from .endpointing import Endpointer

logger = logging.getLogger(__name__)

ANNOUNCE_PREFIX = "hermes-announce:"
_HALLUCINATION = re.compile(r"[\s.…!?,-]*")


@dataclass
class ServerSettings:
    host: str = "0.0.0.0"
    port: int = 10400
    greeting: str = "I'm here"
    vad_threshold: float = 0.5
    silence_s: float = 0.7
    max_utterance_s: float = 30.0
    idle_timeout_s: float = 30.0
    close_phrase: str = "finish conversation"
    slow_notice_s: float = 6.0  # speak slow_notice if the reply hasn't started by then (0 = off)
    slow_notice: str = "Just a moment."
    keepalive_s: float = 40.0  # then repeat keepalive_notice this often (the Pi client gives up after 60 s)
    keepalive_notice: str = "Still working on it."
    allowed_networks: tuple = ()  # ip_network objects; empty = allow any source address
    shared_token: str = ""  # when set, HELO must carry {"token": ...}
    vad_engine: str = "silero"
    vad_model_path: str = ""


class SatelliteHooks(Protocol):
    async def synthesize(self, text: str) -> bytes: ...
    async def transcribe(self, audio: np.ndarray) -> str: ...
    async def on_utterance(self, ep: "Endpoint", text: str, turn_token: str) -> None: ...
    async def on_interrupt(self, ep: "Endpoint") -> None: ...
    async def on_registry_change(self, ep: "Endpoint", online: bool) -> None: ...


@dataclass
class _Out:
    tag: bytes
    payload: bytes = b""
    audio: bool = False


@dataclass
class Endpoint:
    endpoint_id: str
    name: str
    addr: Any
    writer: asyncio.StreamWriter
    endpointer: Endpointer
    session_seq: int = 0
    thread_id: str = ""  # identifies the current wake-to-CLOS conversation; unique across restarts
    session_active: bool = False
    listening: bool = False  # audio gate: open between MIC1 and the end of an utterance
    turn_token: Optional[str] = None
    turn_audio: bool = False  # any speech was queued for the current turn
    turn_cues: set = field(default_factory=set)  # tool cues already said this turn
    last_filler_at: float = 0.0  # monotonic time of the last cue/notice, so they don't pile up
    turn_interrupted: bool = False  # barge-in during the current turn: drop the rest of its speech
    turn_texts: list = field(default_factory=list)  # reply text seen without audio (fallback)
    end_requested: bool = False
    announcement: str = ""  # what the current session opened with, if it was an announcement
    pending_announcements: collections.deque = field(default_factory=collections.deque)
    _out: collections.deque = field(default_factory=collections.deque)
    _out_ready: asyncio.Event = field(default_factory=asyncio.Event)
    _writer_task: Optional[asyncio.Task] = None
    _idle_task: Optional[asyncio.Task] = None
    _tasks: set = field(default_factory=set)
    _announce_seq: int = 0
    _announce_slots: dict = field(default_factory=dict)



class SatelliteServer:
    def __init__(self, hooks: SatelliteHooks, settings: ServerSettings, vad_factory=None):
        self.hooks, self.settings = hooks, settings
        self._vad_factory = vad_factory
        self._endpoints: dict[str, Endpoint] = {}
        self._server: Optional[asyncio.base_events.Server] = None
        self._conn_tasks: set = set()

    # ── lifecycle ────────────────────────────────────────────────────────────

    async def start(self) -> None:
        self._server = await asyncio.start_server(self._handle_conn, self.settings.host, self.settings.port)
        addrs = ", ".join(str(s.getsockname()) for s in self._server.sockets)
        logger.info("Supernova satellite server listening on %s", addrs)

    @property
    def port(self) -> int:
        return self._server.sockets[0].getsockname()[1] if self._server else self.settings.port

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
        for ep in list(self._endpoints.values()):
            with contextlib.suppress(Exception):
                ep.writer.close()
        for task in list(self._conn_tasks):
            task.cancel()
        if self._server is not None:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(self._server.wait_closed(), 5)
        self._server = None
        self._endpoints.clear()

    # ── registry ─────────────────────────────────────────────────────────────

    def get(self, endpoint_id: str) -> Optional[Endpoint]:
        return self._endpoints.get(endpoint_id)

    def endpoints(self) -> list[Endpoint]:
        return list(self._endpoints.values())

    def find_by_thread(self, endpoint_id: str, thread_id: Optional[str]) -> Optional[Endpoint]:
        ep = self._endpoints.get(endpoint_id)
        if ep is None or not thread_id or thread_id != ep.thread_id:
            return None
        return ep

    # ── outbound ─────────────────────────────────────────────────────────────

    def send(self, ep: Endpoint, tag: bytes, payload: bytes = b"", *, audio: bool = False) -> None:
        ep._out.append(_Out(tag, payload, audio))
        ep._out_ready.set()

    def queue_speech(self, ep: Endpoint, pcm: bytes, *, is_reply: bool = True) -> None:
        """Queue speech. ``is_reply=False`` for filler ("Just a moment") that must not count as
        the turn's reply."""
        if not pcm:
            return
        if ep.turn_token is not None:
            if ep.turn_interrupted:
                return
            if is_reply:
                ep.turn_audio = True
        for chunk in P.chunk_pcm(pcm):
            self.send(ep, P.TTS0, chunk, audio=True)

    def drop_queued_speech(self, ep: Endpoint) -> None:
        kept = [o for o in ep._out if not o.audio]
        ep._out.clear()
        ep._out.extend(kept)

    async def _writer_loop(self, ep: Endpoint) -> None:
        try:
            while True:
                await ep._out_ready.wait()
                while ep._out:
                    item = ep._out.popleft()
                    ep.writer.write(P.pack_frame(item.tag, item.payload))
                    await ep.writer.drain()
                ep._out_ready.clear()
        except (ConnectionError, asyncio.CancelledError):
            pass
        except Exception:
            logger.warning("satellite %s: writer failed", ep.endpoint_id, exc_info=True)

    async def flush(self, ep: Endpoint, timeout: float = 5.0) -> None:
        """Wait until everything queued so far has been handed to the socket (tests, shutdown)."""
        deadline = time.monotonic() + timeout
        while ep._out and time.monotonic() < deadline:
            await asyncio.sleep(0.01)

    async def speak(self, ep: Endpoint, text: str, *, is_reply: bool = True) -> bool:
        """Synthesize and queue ``text``. False if synthesis failed or produced nothing."""
        text = (text or "").strip()
        if not text:
            return False
        try:
            pcm = await self.hooks.synthesize(text)
        except Exception:
            logger.warning("satellite %s: speech synthesis failed", ep.endpoint_id, exc_info=True)
            return False
        self.queue_speech(ep, pcm, is_reply=is_reply)
        return bool(pcm)

    # ── sessions ─────────────────────────────────────────────────────────────

    def _spawn(self, ep: Endpoint, coro) -> asyncio.Task:
        task = asyncio.get_running_loop().create_task(coro)
        ep._tasks.add(task)
        task.add_done_callback(ep._tasks.discard)
        return task

    async def _open_session(self, ep: Endpoint, wake_payload: str) -> None:
        self._cancel_idle(ep)
        ep.session_seq += 1
        ep.thread_id = f"wake-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
        ep.session_active, ep.listening, ep.end_requested = True, False, False
        ep.turn_token, ep.turn_audio, ep.turn_texts = None, False, []
        ep.endpointer.reset()
        text, ep.announcement = self.settings.greeting, ""
        if wake_payload:
            # Our own CALL comes back as a short token; anything else is announcement text from a
            # sender that put it straight into CALL (Supernova did; the Atom Echo truncates to 256 B).
            text = ep._announce_slots.pop(wake_payload, None)
            if text is None:
                text = wake_payload
            ep.announcement = text
        seq = ep.session_seq
        await self.speak(ep, text)
        if ep.session_active and ep.session_seq == seq:
            self.send(ep, P.RDY0)

    async def close_session(self, ep: Endpoint) -> None:
        self._cancel_idle(ep)
        was_active = ep.session_active
        ep.session_active, ep.listening = False, False
        ep.turn_token, ep.end_requested = None, False
        ep.endpointer.reset()
        if was_active:
            self.send(ep, P.CLOS)
        self._deliver_next_announcement(ep)

    def _arm_idle(self, ep: Endpoint) -> None:
        self._cancel_idle(ep)
        if self.settings.idle_timeout_s <= 0:
            return
        seq = ep.session_seq

        async def _idle():
            await asyncio.sleep(self.settings.idle_timeout_s)
            if ep.session_active and ep.session_seq == seq and ep.turn_token is None:
                logger.info("satellite %s: idle timeout, closing session", ep.endpoint_id)
                await self.close_session(ep)

        ep._idle_task = self._spawn(ep, _idle())

    @staticmethod
    def _cancel_idle(ep: Endpoint) -> None:
        if ep._idle_task is not None and not ep._idle_task.done():
            ep._idle_task.cancel()
        ep._idle_task = None

    # ── turns ────────────────────────────────────────────────────────────────

    async def _utterance(self, ep: Endpoint, audio: np.ndarray) -> None:
        seq = ep.session_seq
        try:
            text = (await self.hooks.transcribe(audio) or "").strip()
        except Exception:
            logger.warning("satellite %s: transcription failed", ep.endpoint_id, exc_info=True)
            text = ""
        if not ep.session_active or ep.session_seq != seq:
            return
        if not text or _HALLUCINATION.fullmatch(text):
            self.send(ep, P.RDY0)  # nothing usable heard: listen again
            return
        logger.debug("satellite %s heard: %r", ep.endpoint_id, text)
        if self.settings.close_phrase and self.settings.close_phrase in text.lower():
            await self.close_session(ep)
            return
        token = uuid.uuid4().hex
        ep.turn_token, ep.turn_audio, ep.turn_texts, ep.turn_interrupted = token, False, [], False
        ep.turn_cues = set()
        if self.settings.slow_notice_s > 0:
            self._spawn(ep, self._slow_notices(ep, token))
        try:
            await self.hooks.on_utterance(ep, text, token)
        except Exception:
            logger.warning("satellite %s: dispatch failed", ep.endpoint_id, exc_info=True)
            await self.turn_finished(ep, token)

    async def _slow_notices(self, ep: Endpoint, token: str) -> None:
        """Supernova's slow-response notice: say something while the agent is still silent, and
        keep talking now and then so a long tool run doesn't look like a dropped connection."""
        await asyncio.sleep(self.settings.slow_notice_s)
        text = self.settings.slow_notice
        while ep.turn_token == token and not ep.turn_audio and not ep.turn_interrupted:
            # A tool cue just now already told the user we're busy: wait out the gap again.
            quiet_for = time.monotonic() - ep.last_filler_at
            if quiet_for < self.settings.slow_notice_s:
                await asyncio.sleep(self.settings.slow_notice_s - quiet_for)
                continue
            ep.last_filler_at = time.monotonic()
            await self.speak(ep, text, is_reply=False)
            if self.settings.keepalive_s <= 0:
                return
            await asyncio.sleep(self.settings.keepalive_s)
            text = self.settings.keepalive_notice

    async def say_cue(self, ep: Endpoint, text: str, token: Optional[str]) -> None:
        """A short "busy" cue for a running tool; skipped once the reply has started or the turn
        has moved on (it must never talk over the answer)."""
        if ep.turn_token != token or ep.turn_audio or ep.turn_interrupted:
            return
        ep.last_filler_at = time.monotonic()
        logger.info("satellite %s: tool cue %r", ep.endpoint_id, text)
        await self.speak(ep, text, is_reply=False)

    async def turn_finished(self, ep: Endpoint, turn_token: Optional[str]) -> None:
        """The agent is done with a turn: speak any reply text that got no audio, then reopen
        the mic (RDY0), or end the session if the agent asked to."""
        if turn_token is None or ep.turn_token != turn_token:
            return
        texts, had_audio = ep.turn_texts, ep.turn_audio or ep.turn_interrupted
        ep.turn_token, ep.turn_texts = None, []
        if not ep.session_active:
            return
        if texts and not had_audio:
            await self.speak(ep, " ".join(texts))
        if ep.end_requested:
            await self.close_session(ep)
        else:
            self.send(ep, P.RDY0)

    def note_reply_text(self, ep: Endpoint, text: str) -> None:
        """Reply text for the current turn; spoken at turn end only if no audio was produced."""
        if ep.turn_token is not None and text and text.strip():
            ep.turn_texts.append(text.strip())

    async def _interrupt(self, ep: Endpoint) -> None:
        self.drop_queued_speech(ep)
        if ep.turn_token is not None:
            ep.turn_interrupted = True  # no more speech, and no text fallback, for this turn
            with contextlib.suppress(Exception):
                await self.hooks.on_interrupt(ep)

    # ── announcements (server-initiated, Supernova's CALL) ───────────────────

    def announce(self, endpoint_id: str, text: str) -> bool:
        """Speak ``text`` on a satellite. Idle: sent now via CALL. In a session: queued until it
        ends. False when the satellite isn't connected."""
        ep = self._endpoints.get(endpoint_id)
        if ep is None:
            return False
        ep.pending_announcements.append(text)
        if not ep.session_active:
            self._deliver_next_announcement(ep)
        return True

    def _deliver_next_announcement(self, ep: Endpoint) -> None:
        if ep.session_active or not ep.pending_announcements:
            return
        text = ep.pending_announcements.popleft()
        ep._announce_seq += 1
        token = f"{ANNOUNCE_PREFIX}{ep._announce_seq}"
        ep._announce_slots[token] = text
        # Keep at most a few unanswered slots (a satellite that ignored CALL never echoes it).
        while len(ep._announce_slots) > 8:
            ep._announce_slots.pop(next(iter(ep._announce_slots)))
        self.send(ep, P.CALL, token.encode())

    # ── connection handling ─────────────────────────────────────────────────

    def _address_allowed(self, addr) -> bool:
        nets = self.settings.allowed_networks
        if not nets:
            return True
        try:
            ip = ipaddress.ip_address(addr[0])
        except (TypeError, ValueError, IndexError):
            return False
        if ip.version == 6 and ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        return any(ip in net for net in nets)

    def _make_endpointer(self) -> Endpointer:
        if self._vad_factory is not None:
            vad = self._vad_factory()
        else:
            from .vad import make_vad
            vad = make_vad(self.settings.vad_engine, self.settings.vad_model_path or None)
        return Endpointer(vad, self.settings.vad_threshold, self.settings.silence_s,
                          self.settings.max_utterance_s)

    async def _handle_conn(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        self._conn_tasks.add(task)
        addr = writer.get_extra_info("peername")
        ep: Optional[Endpoint] = None
        try:
            if not self._address_allowed(addr):
                logger.warning("satellite connection from %s refused (not in allowed_networks)", addr)
                return
            tag, payload = await asyncio.wait_for(P.read_frame(reader), timeout=30)
            if tag != P.HELO:
                logger.warning("satellite %s: first frame was %r, expected HELO", addr, tag)
                return
            hello = P.parse_helo(payload)
            if self.settings.shared_token and hello.token != self.settings.shared_token:
                logger.warning("satellite %s (%s): bad or missing token", addr, hello.endpoint_id)
                return
            endpointer = await asyncio.to_thread(self._make_endpointer)
            ep = Endpoint(hello.endpoint_id, hello.name, addr, writer, endpointer)
            ep._writer_task = self._spawn(ep, self._writer_loop(ep))
            old = self._endpoints.get(ep.endpoint_id)
            self._endpoints[ep.endpoint_id] = ep
            if old is not None:
                logger.info("satellite %s reconnected; dropping the old connection", ep.endpoint_id)
                with contextlib.suppress(Exception):
                    old.writer.close()
            logger.info("satellite %s (%s) registered from %s", ep.endpoint_id, ep.name, addr)
            with contextlib.suppress(Exception):
                await self.hooks.on_registry_change(ep, True)
            self._deliver_next_announcement(ep)
            while True:
                tag, payload = await P.read_frame(reader)
                await self._on_frame(ep, tag, payload)
        except (asyncio.IncompleteReadError, ConnectionError, asyncio.TimeoutError):
            pass
        except P.ProtocolError as exc:
            logger.warning("satellite %s: protocol error: %s", addr, exc)
        except asyncio.CancelledError:
            pass
        finally:
            self._conn_tasks.discard(task)
            if ep is not None:
                await self._teardown(ep)
            with contextlib.suppress(Exception):
                writer.close()

    async def _teardown(self, ep: Endpoint) -> None:
        if ep.turn_token is not None:
            with contextlib.suppress(Exception):
                await self.hooks.on_interrupt(ep)
        ep.session_active = False
        for t in list(ep._tasks):
            t.cancel()
        if self._endpoints.get(ep.endpoint_id) is ep:
            del self._endpoints[ep.endpoint_id]
            logger.info("satellite %s disconnected", ep.endpoint_id)
            with contextlib.suppress(Exception):
                await self.hooks.on_registry_change(ep, False)

    async def _on_frame(self, ep: Endpoint, tag: bytes, payload: bytes) -> None:
        if tag == P.AUD0:
            if not (ep.session_active and ep.listening and ep.turn_token is None):
                return  # backlog from a finished listening window, or we're talking
            was_recording = ep.endpointer.recording
            utterance = ep.endpointer.feed(pcm_to_float(payload))
            if ep.endpointer.recording and not was_recording:
                self._cancel_idle(ep)  # voice onset
            if utterance is not None:
                self._end_listening(ep, utterance)
        elif tag in (P.WAKE, P.OPEN):
            if ep.turn_token is not None:
                await self._interrupt(ep)
            text = payload.decode("utf-8", errors="replace").strip() if payload else ""
            self._spawn(ep, self._open_session(ep, text))
        elif tag == P.MIC1:
            if ep.session_active and ep.turn_token is None:
                ep.listening = True
                ep.endpointer.reset()
                self._arm_idle(ep)
        elif tag == P.STOP:
            if ep.listening:
                utterance = ep.endpointer.finish()
                if utterance is not None:
                    self._end_listening(ep, utterance)
        elif tag == P.INT0:
            logger.info("satellite %s: barge-in", ep.endpoint_id)
            await self._interrupt(ep)
        elif tag == P.BYE0:
            logger.info("satellite %s: hang-up", ep.endpoint_id)
            await self._interrupt(ep)
            await self.close_session(ep)
        elif tag == P.HELO:
            pass  # re-registration on the same connection: nothing to do
        else:
            logger.debug("satellite %s: ignoring frame %r", ep.endpoint_id, tag)

    def _end_listening(self, ep: Endpoint, utterance: np.ndarray) -> None:
        ep.listening = False
        self._cancel_idle(ep)
        self.send(ep, P.THNK)  # immediately, so the satellite stops streaming and shows thinking
        self._spawn(ep, self._utterance(ep, utterance))


def parse_networks(values: Iterable[str]) -> tuple:
    nets = []
    for value in values:
        value = str(value).strip()
        if value:
            nets.append(ipaddress.ip_network(value, strict=False))
    return tuple(nets)
