import asyncio, logging, time
from typing import Awaitable, Callable, Optional
import numpy as np

from src.guardrails import check_input, guard_output
from src.voice.speech_format import to_speech

log = logging.getLogger("voice")

# TODO(adapt): main.py me graph jaise invoke hota hai, wahi shape yahan rakho
ANSWER_KEYS = ("final_answer", "answer", "message", "response")


async def _no_rewrite(text: str, history: list) -> str:
    return text


class VoiceSession:
    def __init__(self, app, stt, tts, speaker, cfg,
                 rewriter: Optional[Callable[[str, list], Awaitable[str]]] = None,
                 mute: bool = False):
        self.app, self.stt, self.tts, self.speaker, self.cfg = app, stt, tts, speaker, cfg
        self.rewriter = rewriter or _no_rewrite
        self.mute = mute
        self.history: list = []
        self._task: Optional[asyncio.Task] = None
        self._filler_pcm = b""

    # TODO(adapt): AgentState ki asli input key / initial fields
    def _to_state(self, question: str) -> dict:
        return {"question": question}

    async def warmup(self):
        if self.stt:
            await self.stt.atranscribe(np.zeros(16_000, dtype=np.float32))
        if not self.mute and self.tts:
            self._filler_pcm = b"".join([c async for c in self.tts.stream(self.cfg.filler_text)])

    @property
    def busy(self) -> bool:
        return bool(self._task and not self._task.done()) or self.speaker.busy

    def on_utterance(self, audio):
        self.barge_in()
        self._task = asyncio.create_task(self.guarded(self._turn_audio(audio)))

    def barge_in(self):
        if self._task and not self._task.done():
            self._task.cancel()
        self.speaker.flush()

    async def guarded(self, coro):
        try:
            await coro
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("turn failed")
            try:
                await self._say("Sorry, something went wrong. Could you say that again?")
            except Exception:
                pass

    async def _turn_audio(self, audio):
        t0 = time.perf_counter()
        text = await self.stt.atranscribe(audio)
        if text:
            await self.turn_text(text, t_stt=time.perf_counter() - t0)

    async def turn_text(self, text: str, t_stt: float = 0.0):
        print(f"you : {text}")
        v = check_input(text, self.cfg.max_input_chars)
        if not v.allowed:
            log.info("input blocked: %s", v.reason)
            await self._say(v.reply)
            return
        question = await self.rewriter(v.text, self.history)

        filler = asyncio.create_task(self._filler())
        t1 = time.perf_counter()
        try:
            out = await self.app.ainvoke(self._to_state(question))
        finally:
            filler.cancel()
        t_graph = time.perf_counter() - t1

        raw = next((out[k] for k in ANSWER_KEYS if out.get(k)), "")
        spoken = to_speech(guard_output(raw))
        first = await self._say(spoken)
        print(f"[latency] stt={t_stt:.2f}s graph={t_graph:.2f}s "
              f"tts_first_audio={'n/a' if first is None else f'{first:.2f}s'}")
        self.history = (self.history + [(v.text, spoken)])[-6:]

    async def _filler(self):
        await asyncio.sleep(self.cfg.filler_after_s)
        if self.mute:
            print("bot : (filler)")
        elif self._filler_pcm:
            self.speaker.play(self._filler_pcm)

    async def _say(self, text: str) -> Optional[float]:
        if not text:
            return None
        print(f"bot : {text}")
        if self.mute:
            return None
        t0, first = time.perf_counter(), None
        async for pcm in self.tts.stream(text):
            if first is None:
                first = time.perf_counter() - t0
            self.speaker.play(pcm)
        return first