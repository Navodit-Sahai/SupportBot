import asyncio, re
import ormsgpack, websockets

URL = "wss://api.fish.audio/v1/tts/live"
_SENT = re.compile(r"(?<=[.!?।])\s+")


class TTSError(RuntimeError):
    pass


class FishTTS:
    """Har turn ke liye ek naya socket. Barge-in = generator cancel = socket band.
    Isse purane turn ke late frames agle turn me leak nahi ho sakte."""
    def __init__(self, api_key, reference_id=None, model="s2.1-pro", sample_rate=24_000):
        self.key, self.ref, self.model, self.sr = api_key, reference_id, model, sample_rate

    async def stream(self, text: str):
        req = {"text": "", "format": "pcm", "sample_rate": self.sr, "latency": "low",
               "chunk_length": 100, "min_chunk_length": 10, "normalize": True}
        if self.ref:
            req["reference_id"] = self.ref
        ws = await websockets.connect(
            URL, max_size=None,
            additional_headers={"Authorization": f"Bearer {self.key}", "model": self.model})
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
    async def _send(ws, text):
        for s in (x.strip() for x in _SENT.split(text) if x.strip()):
            await ws.send(ormsgpack.packb({"event": "text", "text": s + " "}))
            await ws.send(ormsgpack.packb({"event": "flush"}))   # har sentence turant synth
        await ws.send(ormsgpack.packb({"event": "stop"}))