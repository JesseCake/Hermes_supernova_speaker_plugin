"""Utterance endpointing: turns a stream of mic audio into finished utterances.

Same behaviour as Supernova's ``BaseVoiceInterface._process_audio_chunk``: audio is fed to VAD
in 100 ms frames; on voice onset the last second of audio is prepended so the start of the
utterance is never clipped; brief pauses are kept; once silence exceeds ``silence_s`` the
utterance is complete.
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from .protocol import SAMPLE_RATE

VAD_FRAME_SAMPLES = 1600  # 100 ms at 16 kHz
LOOKBACK_S = 1.0
MIN_UTTERANCE_S = 0.2


class Endpointer:
    def __init__(self, vad: Callable[[np.ndarray], float], threshold: float = 0.5,
                 silence_s: float = 0.7, max_utterance_s: float = 30.0):
        self.vad, self.threshold = vad, threshold
        self.silence_s, self.max_utterance_s = silence_s, max_utterance_s
        self.reset()

    def reset(self) -> None:
        """Forget all audio and VAD state (start of a new listening window)."""
        self._pending = np.zeros(0, np.float32)
        self._lookback = np.zeros(0, np.float32)
        self._frames: list[np.ndarray] = []
        self._samples = 0
        self._silence = 0
        self.recording = False
        reset = getattr(self.vad, "reset", None)
        if callable(reset):
            reset()

    def feed(self, chunk: np.ndarray) -> Optional[np.ndarray]:
        """Feed float32 mono 16 kHz audio. Returns the utterance once it ends, else None."""
        self._pending = np.concatenate((self._pending, chunk.astype(np.float32, copy=False)))
        while len(self._pending) >= VAD_FRAME_SAMPLES:
            frame = self._pending[:VAD_FRAME_SAMPLES]
            self._pending = self._pending[VAD_FRAME_SAMPLES:]
            done = self._step(frame)
            if done is not None:
                return done
        return None

    def _step(self, frame: np.ndarray) -> Optional[np.ndarray]:
        voiced = self.vad(frame) >= self.threshold
        if voiced:
            if not self.recording:
                self.recording = True
                if self._lookback.size:
                    self._append(self._lookback)
            self._silence = 0
            self._append(frame)
        elif self.recording:
            self._append(frame)
            self._silence += len(frame)
            if self._silence / SAMPLE_RATE > self.silence_s:
                return self.finish()
        if self.recording and self._samples / SAMPLE_RATE >= self.max_utterance_s:
            return self.finish()
        self._lookback = np.concatenate((self._lookback, frame))[-int(LOOKBACK_S * SAMPLE_RATE):]
        return None

    def _append(self, audio: np.ndarray) -> None:
        self._frames.append(audio)
        self._samples += len(audio)

    def finish(self) -> Optional[np.ndarray]:
        """End the utterance now (silence timeout or a STOP frame). None if it was too short."""
        if not self.recording:
            return None
        audio = np.concatenate(self._frames) if self._frames else np.zeros(0, np.float32)
        self.reset()
        return audio if audio.size >= MIN_UTTERANCE_S * SAMPLE_RATE else None
