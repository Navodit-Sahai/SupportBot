import asyncio, queue, threading
import numpy as np
import sounddevice as sd


class Mic:
    def __init__(self, rate=16_000, chunk=512):
        self.rate, self.chunk = rate, chunk
        self.q: asyncio.Queue = asyncio.Queue()
        self._stream = None

    def start(self):
        loop = asyncio.get_running_loop()

        def cb(indata, frames, t, status):
            loop.call_soon_threadsafe(self.q.put_nowait, indata[:, 0].copy())

        self._stream = sd.InputStream(samplerate=self.rate, channels=1, dtype="float32",
                                      blocksize=self.chunk, callback=cb)
        self._stream.start()

    async def chunks(self):
        while True:
            yield await self.q.get()

    def stop(self):
        if self._stream:
            self._stream.stop(); self._stream.close()


class Speaker:
    """PCM16 mono playout, alag thread me. flush() = instant barge-in."""
    def __init__(self, rate: int):
        self._q: queue.Queue = queue.Queue()
        self._s = sd.RawOutputStream(samplerate=rate, channels=1, dtype="int16")
        self._s.start()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            buf = self._q.get()
            try:
                self._s.write(buf)
            except Exception:       # flush ke beech abort hua
                pass
            finally:
                self._q.task_done()

    def play(self, pcm: bytes):
        if pcm:
            self._q.put(pcm)

    def flush(self):
        with self._q.mutex:
            n = len(self._q.queue)
            self._q.queue.clear()
            self._q.unfinished_tasks = max(0, self._q.unfinished_tasks - n)
        try:
            self._s.abort(); self._s.start()
        except Exception:
            pass

    @property
    def busy(self) -> bool:
        return self._q.unfinished_tasks > 0


class NullSpeaker:
    busy = False
    def play(self, pcm): pass
    def flush(self): pass