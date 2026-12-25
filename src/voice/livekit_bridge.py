"""LiveKit WebRTC <-> LangGraph Voice AI bridge.

Uses our own:
- Pure-NumPy Endpointer (VAD + barge-in via AudioSource.clear_queue)
- Free local input guardrails
- Groq Whisper STT (16 kHz PCM16 from LiveKit AudioStream)
- LangGraph workflow with progressive fillers
- FishTTS (24 kHz PCM16 pushed directly to LiveKit AudioSource)
"""
from __future__ import annotations

import asyncio
import os
from typing import Optional

import numpy as np
from livekit import api, rtc

from config import VOICE
from src.graph import build_graph
from src.guardrails.input_guard import check_input
from src.state import new_state
from src.voice.speech_format import to_speech
from src.voice.stt import STT
from src.voice.tts import (
    DEFAULT_GROQ_TTS_MODEL,
    DEFAULT_GROQ_TTS_VOICE,
    FishTTS,
    GroqTTS,
    TTSError,
)
from src.voice.vad import Endpointer

DEFAULT_GREETING = "Hello! I'm your support assistant. How can I help you today?"
FILLER_INTERVAL_S = 3.5
FOLLOWUP_FILLERS = (
    "Still checking the details for you, one moment please.",
    "Just verifying that information in our docs.",
    "Almost there, thank you for holding.",
)


class VoiceRuntime:
    """Shared models/clients initialized once for the server process."""

    def __init__(self) -> None:
        self.graph = build_graph()
        self.stt = STT.from_config(VOICE)
        groq_key = os.getenv("GROQ_API_KEY", "").strip()
        fish_key = os.getenv("FISH_API_KEY", "").strip()
        fish_ref = os.getenv("FISH_REFERENCE_ID", "").strip() or None
        tts_provider = os.getenv("TTS_PROVIDER", "groq").strip().lower()

        if tts_provider == "fish" and fish_key:
            self.tts: Optional[GroqTTS | FishTTS] = FishTTS(
                api_key=fish_key,
                reference_id=fish_ref,
                model=VOICE.fish_model,
                sample_rate=VOICE.fish_rate,
            )
        elif groq_key:
            self.tts = GroqTTS(
                api_key=groq_key,
                model=os.getenv("GROQ_TTS_MODEL", DEFAULT_GROQ_TTS_MODEL).strip()
                or DEFAULT_GROQ_TTS_MODEL,
                voice=os.getenv("GROQ_TTS_VOICE", DEFAULT_GROQ_TTS_VOICE).strip()
                or DEFAULT_GROQ_TTS_VOICE,
                sample_rate=VOICE.fish_rate,
            )
        elif fish_key:
            self.tts = FishTTS(
                api_key=fish_key,
                reference_id=fish_ref,
                model=VOICE.fish_model,
                sample_rate=VOICE.fish_rate,
            )
        else:
            self.tts = None


def create_livekit_token(
    room_name: str,
    identity: str,
    name: Optional[str] = None,
) -> str:
    api_key = os.getenv("LIVEKIT_API_KEY", "").strip()
    api_secret = os.getenv("LIVEKIT_API_SECRET", "").strip()
    if not api_key or not api_secret:
        raise RuntimeError("Missing LIVEKIT_API_KEY or LIVEKIT_API_SECRET")

    token = (
        api.AccessToken(api_key=api_key, api_secret=api_secret)
        .with_identity(identity)
        .with_name(name or identity)
        .with_grants(
            api.VideoGrants(
                room_join=True,
                room=room_name,
                can_publish=True,
                can_subscribe=True,
            )
        )
    )
    return token.to_jwt()


class LiveKitCallSession:
    """Manages one live LiveKit room session for the AI voice agent."""

    def __init__(self, room_name: str, runtime: VoiceRuntime) -> None:
        self.room_name = room_name
        self.runtime = runtime
        self.room = rtc.Room()
        self.audio_source = rtc.AudioSource(
            sample_rate=VOICE.fish_rate, num_channels=1
        )
        self.endpointer = Endpointer(
            rate=VOICE.mic_rate,
            threshold=VOICE.vad_threshold,
            end_silence_ms=VOICE.end_silence_ms,
            min_ms=VOICE.min_utterance_ms,
        )
        self._in_buf = np.empty(0, dtype=np.float32)
        self._tts_task: Optional[asyncio.Task] = None
        self._turn_task: Optional[asyncio.Task] = None
        self._stream_tasks: list[asyncio.Task] = []
        self._done = asyncio.Event()
        self._greeted = False

    @staticmethod
    def _log(msg: str) -> None:
        print(msg, flush=True)

    async def run(self) -> None:
        lk_url = os.getenv("LIVEKIT_URL", "").strip()
        if not lk_url:
            raise RuntimeError("Missing LIVEKIT_URL")

        agent_token = create_livekit_token(
            room_name=self.room_name,
            identity="voicebot-agent",
            name="Support Assistant",
        )

        @self.room.on("track_subscribed")
        def on_track_subscribed(
            track: rtc.Track,
            publication: rtc.RemoteTrackPublication,
            participant: rtc.RemoteParticipant,
        ) -> None:
            if track.kind == rtc.TrackKind.KIND_AUDIO:
                t = asyncio.create_task(self._consume_audio(track))
                self._stream_tasks.append(t)
                if not self._greeted:
                    self._greeted = True
                    self._start_tts(DEFAULT_GREETING)

        @self.room.on("participant_disconnected")
        def on_participant_disconnected(participant: rtc.RemoteParticipant) -> None:
            if len(self.room.remote_participants) == 0:
                self._done.set()

        @self.room.on("disconnected")
        def on_disconnected() -> None:
            self._done.set()

        await self.room.connect(lk_url, agent_token)
        local_track = rtc.LocalAudioTrack.create_audio_track(
            "agent-voice", self.audio_source
        )
        await self.room.local_participant.publish_track(local_track)
        self._log(f"[livekit] agent joined room={self.room_name}")

        try:
            await self._done.wait()
        finally:
            await self._cancel_active_tasks()
            await self.room.disconnect()
            self._log(f"[livekit] agent left room={self.room_name}")

    async def _consume_audio(self, track: rtc.Track) -> None:
        stream = rtc.AudioStream(
            track=track, sample_rate=VOICE.mic_rate, num_channels=1
        )
        async for event in stream:
            pcm = np.frombuffer(event.frame.data, dtype=np.int16)
            samples = pcm.astype(np.float32) / 32768.0
            if samples.size == 0:
                continue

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
        if self._tts_task and not self._tts_task.done():
            self._tts_task.cancel()
            try:
                await self._tts_task
            except asyncio.CancelledError:
                pass
        self.audio_source.clear_queue()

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

            self._log(f"[livekit] caller: {text}")
            guard = check_input(text)
            if not guard.allowed:
                self._log(f"[livekit] guardrail blocked ({guard.reason})")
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
            self._log(f"[livekit] agent ({resp.get('classification')}): {spoken}")

            if self._tts_task and not self._tts_task.done():
                await self._tts_task
            self._start_tts(spoken)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._log(f"[livekit] turn error: {exc}")

    async def _filler_loop(self, done_event: asyncio.Event) -> None:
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
            self._log(f"[livekit] TTS not configured; skipping: {text}")
            return

        self._log(f"[livekit] speaking: {text}")

        pcm_rem = b""
        try:
            async for pcm_chunk in self.runtime.tts.stream(text):
                if not pcm_chunk:
                    continue
                data = pcm_rem + pcm_chunk
                even_len = len(data) - (len(data) % 2)
                pcm_rem = data[even_len:]
                if even_len == 0:
                    continue

                frame = rtc.AudioFrame(
                    data=data[:even_len],
                    sample_rate=VOICE.fish_rate,
                    num_channels=1,
                    samples_per_channel=even_len // 2,
                )
                await self.audio_source.capture_frame(frame)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._log(f"[livekit] TTS error: {exc}")

    async def _cancel_active_tasks(self) -> None:
        for task in (self._turn_task, self._tts_task, *self._stream_tasks):
            if task and not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
