"""Lightweight pure-NumPy adaptive RMS Voice Activity Detector (no PyTorch)."""
from __future__ import annotations

import collections
from typing import Optional, Tuple

import numpy as np


class Endpointer:
    """feed(chunk) -> ("start", None) | ("end", audio_float32) | None"""

    def __init__(
        self,
        rate: int = 16_000,
        threshold: float = 0.5,
        end_silence_ms: int = 600,
        min_ms: int = 300,
    ) -> None:
        self.rate = rate
        self.threshold = threshold
        self.end_silence_samples = int(rate * end_silence_ms / 1000)
        self.min_samples = int(rate * min_ms / 1000)

        self.preroll: collections.deque = collections.deque(maxlen=10)
        self.buf: list[np.ndarray] = []
        self.in_speech = False
        self._silence_samples = 0
        self._speech_streak = 0
        self._noise_floor = 0.005

    def feed(self, chunk: np.ndarray) -> Optional[Tuple[str, Optional[np.ndarray]]]:
        rms = float(np.sqrt(np.mean(chunk * chunk))) if chunk.size else 0.0
        speech_thresh = max(0.015, self._noise_floor * (2.5 + self.threshold))
        is_speech = rms >= speech_thresh

        if not self.in_speech:
            if is_speech:
                self._speech_streak += 1
                self.preroll.append(chunk)
                if self._speech_streak >= 2:
                    self.in_speech = True
                    self._silence_samples = 0
                    self.buf = list(self.preroll)
                    self.preroll.clear()
                    return "start", None
                return None

            self._speech_streak = 0
            self._noise_floor = float(
                np.clip(0.95 * self._noise_floor + 0.05 * rms, 0.002, 0.05)
            )
            self.preroll.append(chunk)
            return None

        self.buf.append(chunk)
        if is_speech:
            self._silence_samples = 0
            return None

        self._silence_samples += len(chunk)
        if self._silence_samples >= self.end_silence_samples:
            self.in_speech = False
            self._silence_samples = 0
            self._speech_streak = 0
            audio = np.concatenate(self.buf)
            self.buf = []
            return ("end", audio) if len(audio) >= self.min_samples else None
        return None
