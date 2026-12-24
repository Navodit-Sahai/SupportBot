"""Twilio Media Streams <-> LangGraph Voice AI bridge.

Converts Twilio 8 kHz mu-law audio to 16 kHz float32 for Silero VAD + Whisper STT,
runs the existing LangGraph workflow, and streams FishTTS 24 kHz PCM16 back as
8 kHz mu-law frames with barge-in support.
"""
from __future__ import annotations

import asyncio
import audioop
import base64
import json
import os
from typing import Any, Optional

import numpy as np

from config import VOICE
from src.graph import build_graph
from src.guardrails.input_guard import check_input
from src.state import new_state
from src.voice.speech_format import to_speech
from src.voice.stt import STT
from src.voice.tts import FishTTS, TTSError
from src.voice.vad import Endpointer

TWILIO_RATE = 8_000
TWILIO_FRAME_BYTES = 160  # 20 ms at 8 kHz mu-law (1 byte/sample)
DEFAULT_GREETING = "Hello! I'm your support assistant. How can I help you today?"
FILLER_INTERVAL_S = 3.5
FOLLOWUP_FILLERS = (
    "Still checking the details for you, one moment please.",
    "Just verifying that information in our docs.",
    "Almost there, thank you for holding.",
)


class VoiceRuntime:
    """Shared heavy models initialized once for the server process."""

    def __init__(self) -> None:
        self.graph = build_graph()
        self.stt = STT.from_config(VOICE)
        fish_key = os.getenv("FISH_API_KEY", "").strip()
        fish_ref = os.getenv("FISH_REFERENCE_ID", "").strip() or None
        self.tts: Optional[FishTTS] = (
            FishTTS(
                api_key=fish_key,
                reference_id=fish_ref,
                model=VOICE.fish_model,
                sample_rate=VOICE.fish_rate,
            )
            if fish_key
            else None
        )


def ulaw8k_to_float16k(
    ulaw_bytes: bytes, ratecv_state: Any
) -> tuple[np.ndarray, Any]:
    """Decode Twilio 8 kHz mu-law bytes into 16 kHz float32 samples in [-1, 1]."""
    pcm8k = audioop.ulaw2lin(ulaw_bytes, 2)
    pcm16k, next_state = audioop.ratecv(
        pcm8k, 2, 1, TWILIO_RATE, VOICE.mic_rate, ratecv_state
    )
    samples = np.frombuffer(pcm16k, dtype=np.int16).astype(np.float32) / 32768.0
    return samples, next_state


def pcm_to_ulaw8k(
    pcm_bytes: bytes, src_rate: int, ratecv_state: Any
) -> tuple[bytes, Any]:
    """Resample PCM16 mono audio from src_rate to 8 kHz mu-law for Twilio."""
    pcm8k, next_state = audioop.ratecv(
        pcm_bytes, 2, 1, src_rate, TWILIO_RATE, ratecv_state
    )
    return audioop.lin2ulaw(pcm8k, 2), next_state


class TwilioCallSession:
    """Manages one live Twilio Media Streams WebSocket call."""

    def __init__(self, ws: Any, runtime: VoiceRuntime) -> None:
        self.ws = ws
        self.runtime = runtime
        self.stream_sid: Optional[str] = None
        self.call_sid: Optional[str] = None

        self.endpointer = Endpointer(
            rate=VOICE.mic_rate,
            threshold=VOICE.vad_threshold,
            end_silence_ms=VOICE.end_silence_ms,
            min_ms=VOICE.min_utterance_ms,
        )
        self._in_ratecv_state: Any = None
        self._in_buf = np.empty(0, dtype=np.float32)

        self._send_lock = asyncio.Lock()
        self._tts_task: Optional[asyncio.Task] = None
        self._turn_task: Optional[asyncio.Task] = None

    async def run(self) -> None:
        """Main WebSocket receive loop for Twilio Media Streams events."""
        try:
            while True:
                raw = await self.ws.receive_text()
                msg = json.loads(raw)
                event = msg.get("event")

                if event == "connected":
                    continue
                if event == "start":
                    start = msg.get("start", {})
                    self.stream_sid = start.get("streamSid")
                    self.call_sid = start.get("callSid")
                    print(f"[twilio] call started: callSid={self.call_sid} streamSid={self.stream_sid}")
                    self._start_tts(DEFAULT_GREETING)
                elif event == "media":
                    payload = msg.get("media", {}).get("payload")
                    if payload:
                        await self._handle_media(base64.b64decode(payload))
                elif event == "stop":
                    print(f"[twilio] call stopped: callSid={self.call_sid}")
                    break
        finally:
            await self._cancel_active_tasks()

    async def _handle_media(self, ulaw_bytes: bytes) -> None:
        samples, self._in_ratecv_state = ulaw8k_to_float16k(
            ulaw_bytes, self._in_ratecv_state
        )
        if samples.size == 0:
            return

        self._in_buf = np.concatenate((self._in_buf, samples))
        while self._in_buf.size >= VOICE.vad_chunk:
            chunk = self._in_buf[: VOICE.vad_chunk]
            self._in_buf = self._in_buf[VOICE.vad_chunk :]

            ev = self.endpointer.feed(chunk)
            if not ev:
                continue

            kind, audio = ev
            if kind == "start":
                await self._barge_in()
            elif kind == "end" and audio is not None:
                self._start_turn(audio)

    async def _barge_in(self) -> None:
        """Interrupt active AI speech when the caller starts talking."""
        if self._tts_task and not self._tts_task.done():
            self._tts_task.cancel()
            try:
                await self._tts_task
            except asyncio.CancelledError:
                pass
        await self._send_clear()

    def _start_turn(self, audio: np.ndarray) -> None:
        if self._turn_task and not self._turn_task.done():
            self._turn_task.cancel()
        self._turn_task = asyncio.create_task(self._process_turn(audio))

    async def _process_turn(self, audio: np.ndarray) -> None:
        try:
            text = (await self.runtime.stt.atranscribe(audio)).strip()
            if not text:
                return
            if len(text) > VOICE.max_input_chars:
                text = text[: VOICE.max_input_chars]

            print(f"[twilio] caller: {text}")
            guard = check_input(text)
            if not guard.allowed:
                print(f"[twilio] guardrail blocked ({guard.reason})")
                if guard.reply:
                    self._start_tts(guard.reply)
                return

            done_event = asyncio.Event()
            filler_task = asyncio.create_task(self._filler_loop(done_event))
            try:
                result = await asyncio.to_thread(
                    self.runtime.graph.invoke, new_state(text)
                )
            finally:
                done_event.set()
                filler_task.cancel()
                try:
                    await filler_task
                except asyncio.CancelledError:
                    pass

            resp = result.get("final_response", {})
            answer = resp.get("answer", "")
            spoken = to_speech(answer) or "I'm sorry, I didn't catch a response for that."
            print(f"[twilio] agent ({resp.get('classification')}): {spoken}")

            if self._tts_task and not self._tts_task.done():
                await self._tts_task
            self._start_tts(spoken)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            print(f"[twilio] turn error: {exc}")

    async def _filler_loop(self, done_event: asyncio.Event) -> None:
        """Play progressive fillers while LangGraph is retrieving/generating/verifying."""
        fillers = (VOICE.filler_text, *FOLLOWUP_FILLERS)
        wait_s = VOICE.filler_after_s
        idx = 0
        while not done_event.is_set():
            try:
                await asyncio.wait_for(done_event.wait(), timeout=wait_s)
                return
            except asyncio.TimeoutError:
                pass

            if self._tts_task and not self._tts_task.done():
                await self._tts_task
            if done_event.is_set():
                return

            self._start_tts(fillers[idx % len(fillers)])
            idx += 1
            wait_s = FILLER_INTERVAL_S

    def _start_tts(self, text: str) -> None:
        if not text:
            return
        if self._tts_task and not self._tts_task.done():
            self._tts_task.cancel()
        self._tts_task = asyncio.create_task(self._speak(text))

    async def _speak(self, text: str) -> None:
        if self.runtime.tts is None:
            print(f"[twilio] FISH_API_KEY not set; skipping TTS for: {text}")
            return

        out_state: Any = None
        pcm_rem = b""
        ulaw_rem = b""
        try:
            async for pcm_chunk in self.runtime.tts.stream(text):
                if not pcm_chunk:
                    continue
                data = pcm_rem + pcm_chunk
                even_len = len(data) - (len(data) % 2)
                pcm_rem = data[even_len:]
                if even_len == 0:
                    continue

                ulaw_bytes, out_state = pcm_to_ulaw8k(
                    data[:even_len], VOICE.fish_rate, out_state
                )
                ulaw_buf = ulaw_rem + ulaw_bytes
                idx = 0
                while idx + TWILIO_FRAME_BYTES <= len(ulaw_buf):
                    await self._send_media(ulaw_buf[idx : idx + TWILIO_FRAME_BYTES])
                    idx += TWILIO_FRAME_BYTES
                ulaw_rem = ulaw_buf[idx:]

            if ulaw_rem:
                await self._send_media(ulaw_rem)
        except asyncio.CancelledError:
            raise
        except TTSError as exc:
            print(f"[twilio] TTS error: {exc}")

    async def _send_media(self, ulaw_frame: bytes) -> None:
        if not self.stream_sid:
            return
        payload = base64.b64encode(ulaw_frame).decode("ascii")
        msg = json.dumps({
            "event": "media",
            "streamSid": self.stream_sid,
            "media": {"payload": payload},
        })
        async with self._send_lock:
            await self.ws.send_text(msg)

    async def _send_clear(self) -> None:
        if not self.stream_sid:
            return
        msg = json.dumps({"event": "clear", "streamSid": self.stream_sid})
        async with self._send_lock:
            await self.ws.send_text(msg)

    async def _cancel_active_tasks(self) -> None:
        for task in (self._turn_task, self._tts_task):
            if task and not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
