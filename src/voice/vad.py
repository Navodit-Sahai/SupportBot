import collections
import numpy as np
import torch
from silero_vad import load_silero_vad, VADIterator


class Endpointer:
    """feed(chunk) -> ("start", None) | ("end", audio_float32) | None"""
    def __init__(self, rate=16_000, threshold=0.5, end_silence_ms=600, min_ms=300):
        self.vad = VADIterator(load_silero_vad(), threshold=threshold, sampling_rate=rate,
                               min_silence_duration_ms=end_silence_ms, speech_pad_ms=100)
        self.min_samples = int(rate * min_ms / 1000)
        self.preroll = collections.deque(maxlen=10)     # ~320ms, shuru ke shabd na kate
        self.buf, self.in_speech = [], False

    def feed(self, chunk: np.ndarray):
        ev = self.vad(torch.from_numpy(chunk))
        if not self.in_speech:
            if ev and "start" in ev:
                self.in_speech = True
                self.buf = list(self.preroll) + [chunk]
                return "start", None
            self.preroll.append(chunk)
            return None
        self.buf.append(chunk)
        if ev and "end" in ev:
            self.in_speech = False
            audio, self.buf = np.concatenate(self.buf), []
            self.vad.reset_states()
            return ("end", audio) if len(audio) >= self.min_samples else None
        return None