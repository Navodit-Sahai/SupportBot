"""Text-to-Speech backends: Groq Orpheus, EdgeTTS (unlimited free), and Fish Audio."""
from __future__ import annotations

import asyncio
import io
import re
import wave
from typing import AsyncIterator, Optional

import httpx
import numpy as np
import ormsgpack
import websockets

FISH_URL = "wss://api.fish.audio/v1/tts/live"
GROQ_TTS_URL = "https://api.groq.com/openai/v1/audio/speech"
DEFAULT_GROQ_TTS_MODEL = "canopylabs/orpheus-v1-english"
DEFAULT_GROQ_TTS_VOICE = "hannah"
DEFAULT_EDGE_VOICE = "en-US-AriaNeural"
_SENT = re.compile(r"(?<=[.!?।])\s+")


class TTSError(RuntimeError):
    pass


def _decode_wav_to_pcm16(wav_bytes: bytes, target_rate: int) -> bytes:
    """Extract mono PCM16 bytes from WAV and resample to target_rate if needed."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        channels = wf.getnchannels()
        src_rate = wf.getframerate()
        sampwidth = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())

    if sampwidth != 2:
        raise TTSError(f"Unsupported WAV sample width: {sampwidth}")

    pcm = np.frombuffer(raw, dtype=np.int16)
    if channels > 1:
        pcm = pcm.reshape(-1, channels).mean(axis=1).astype(np.int16)

    if src_rate != target_rate and pcm.size > 0:
        new_len = max(1, int(round(pcm.size * target_rate / src_rate)))
        x_old = np.linspace(0.0, 1.0, pcm.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, new_len, endpoint=False)
        pcm = np.interp(x_new, x_old, pcm.astype(np.float32)).astype(np.int16)

    return pcm.tobytes()


class EdgeTTS:
    """Unlimited free Microsoft Edge neural TTS decoded to PCM16 via miniaudio."""

    def __init__(
        self, voice: str = DEFAULT_EDGE_VOICE, sample_rate: int = 24_000
    ) -> None:
        self.voice = voice
        self.sr = sample_rate

    async def stream(self, text: str) -> AsyncIterator[bytes]:
        import edge_tts
        import miniaudio

        cleaned = text.strip()
        if not cleaned:
            return

        mp3_buf = bytearray()
        comm = edge_tts.Communicate(cleaned, self.voice)
        async for chunk in comm.stream():
            if chunk["type"] == "audio":
                mp3_buf.extend(chunk["data"])

        if not mp3_buf:
            return

        decoded = await asyncio.to_thread(
            miniaudio.decode,
            bytes(mp3_buf),
            output_format=miniaudio.SampleFormat.SIGNED16,
            nchannels=1,
            sample_rate=self.sr,
        )
        pcm = decoded.samples.tobytes()
        for i in range(0, len(pcm), 4800):
            yield pcm[i : i + 4800]


class GroqTTS:
    """Groq Orpheus TTS (1 request per turn to save RPM, with EdgeTTS fallback)."""

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_GROQ_TTS_MODEL,
        voice: str = DEFAULT_GROQ_TTS_VOICE,
        sample_rate: int = 24_000,
    ) -> None:
        self.key = api_key
        self.model = model
        self.voice = voice
        self.sr = sample_rate
        self._fallback = EdgeTTS(sample_rate=sample_rate)

    async def stream(self, text: str) -> AsyncIterator[bytes]:
        cleaned = text.strip()
        if not cleaned:
            return

        headers = {
            "Authorization": f"Bearer {self.key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "voice": self.voice,
            "input": cleaned,
            "response_format": "wav",
        }
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(GROQ_TTS_URL, json=payload, headers=headers)

        if resp.status_code in (400, 429):
            print(
                f"[tts] Groq TTS ({resp.status_code}), falling back to EdgeTTS",
                flush=True,
            )
            async for chunk in self._fallback.stream(cleaned):
                yield chunk
            return

        if resp.status_code >= 400:
            raise TTSError(f"Groq TTS error ({resp.status_code}): {resp.text}")

        pcm = _decode_wav_to_pcm16(resp.content, self.sr)
        for i in range(0, len(pcm), 4800):  # ~100ms slices at 24kHz PCM16
            yield pcm[i : i + 4800]


class FishTTS:
    """Har turn ke liye ek naya socket. Barge-in = generator cancel = socket band."""

    def __init__(
        self,
        api_key: str,
        reference_id: Optional[str] = None,
        model: str = "s2.1-pro",
        sample_rate: int = 24_000,
    ) -> None:
        self.key, self.ref, self.model, self.sr = (
            api_key,
            reference_id,
            model,
            sample_rate,
        )

    async def stream(self, text: str):
        req = {
            "text": "",
            "format": "pcm",
            "sample_rate": self.sr,
            "latency": "low",
            "chunk_length": 100,
            "min_chunk_length": 10,
            "normalize": True,
        }
        if self.ref:
            req["reference_id"] = self.ref
        ws = await websockets.connect(
            FISH_URL,
            max_size=None,
            additional_headers={
                "Authorization": f"Bearer {self.key}",
                "model": self.model,
            },
        )
        sender = None
        try:
            await ws.send(ormsgpack.packb({"event": "start", "request": req}))
            sender = asyncio.create_task(self._send(ws, text))
            async for raw in ws:
                msg = ormsgpack.unpackb(raw)
                ev = msg.get("event")
                if ev == "audio":
                    yield msg["audio"]
                elif ev == "finish":
                    if msg.get("reason") == "error":
                        raise TTSError("fish finished with error")
                    break
                elif ev == "error":
                    raise TTSError(msg.get("error", "unknown"))
        finally:
            if sender:
                sender.cancel()
            await ws.close()

    @staticmethod
    async def _send(ws, text: str):
        for s in (x.strip() for x in _SENT.split(text) if x.strip()):
            await ws.send(ormsgpack.packb({"event": "text", "text": s + " "}))
            await ws.send(ormsgpack.packb({"event": "flush"}))
        await ws.send(ormsgpack.packb({"event": "stop"}))
