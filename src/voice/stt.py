"""Speech-to-Text using Groq Whisper API (fast, free tier, zero local download).

Falls back to local faster-whisper only when GROQ_API_KEY is not set.
"""
from __future__ import annotations

import asyncio
import io
import os
import wave
from typing import Optional

import httpx
import numpy as np
from dotenv import load_dotenv

load_dotenv()

GROQ_STT_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
DEFAULT_GROQ_STT_MODEL = "whisper-large-v3-turbo"
SAMPLE_RATE = 16_000


def _float32_to_wav_bytes(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> bytes:
    """Encode float32 [-1, 1] mono audio into 16-bit PCM WAV bytes in memory."""
    clipped = np.clip(audio, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


class STT:
    def __init__(
        self,
        model: str = "small",
        device: str = "cpu",
        compute: str = "int8",
        language: Optional[str] = None,
    ) -> None:
        self.language = language
        self.api_key = os.getenv("GROQ_API_KEY", "").strip()
        self.groq_model = (
            os.getenv("GROQ_STT_MODEL", DEFAULT_GROQ_STT_MODEL).strip()
            or DEFAULT_GROQ_STT_MODEL
        )
        self.m = None

        if not self.api_key:
            from faster_whisper import WhisperModel

            self.m = WhisperModel(model, device=device, compute_type=compute)

    @classmethod
    def from_config(cls, cfg) -> "STT":
        if os.getenv("GROQ_API_KEY", "").strip():
            return cls(language=cfg.stt_language)

        import torch

        if torch.cuda.is_available():
            try:
                return cls(cfg.stt_model, "cuda", "float16", cfg.stt_language)
            except Exception as e:
                print(f"[stt] GPU failed ({e}); falling back to CPU")
        return cls(cfg.stt_model, "cpu", cfg.stt_compute, cfg.stt_language)

    def transcribe(self, audio: np.ndarray) -> str:
        if self.api_key:
            wav_bytes = _float32_to_wav_bytes(audio)
            data = {"model": self.groq_model, "response_format": "json"}
            if self.language:
                data["language"] = self.language
            headers = {"Authorization": f"Bearer {self.api_key}"}
            files = {"file": ("audio.wav", wav_bytes, "audio/wav")}
            with httpx.Client(timeout=30.0) as client:
                resp = client.post(
                    GROQ_STT_URL, data=data, files=files, headers=headers
                )
                resp.raise_for_status()
                return (resp.json().get("text") or "").strip()

        segs, _ = self.m.transcribe(
            audio,
            language=self.language,
            beam_size=1,
            condition_on_previous_text=False,
            without_timestamps=True,
        )
        keep = [
            s.text.strip()
            for s in segs
            if not (s.no_speech_prob > 0.6 and s.avg_logprob < -1.0)
        ]
        return " ".join(keep).strip()

    async def atranscribe(self, audio: np.ndarray) -> str:
        return await asyncio.to_thread(self.transcribe, audio)
