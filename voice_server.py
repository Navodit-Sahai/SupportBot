"""FastAPI server for LiveKit WebRTC Voice AI calling (100% custom STT/TTS/LangGraph).

Usage:
    uvicorn voice_server:app --host 0.0.0.0 --port 8000
    Open http://localhost:8000/ (or your Render URL) to start a live voice call.
"""
from __future__ import annotations

import asyncio
import os
import uuid
from contextlib import asynccontextmanager
from typing import Dict, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from src.voice.livekit_bridge import (
    LiveKitCallSession,
    VoiceRuntime,
    create_livekit_token,
)

load_dotenv()

_runtime: Optional[VoiceRuntime] = None
_active_rooms: Dict[str, asyncio.Task] = {}


def get_runtime() -> VoiceRuntime:
    global _runtime
    if _runtime is None:
        _runtime = VoiceRuntime()
    return _runtime


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_runtime()
    yield
    for task in _active_rooms.values():
        task.cancel()


app = FastAPI(title="VoiceBot LiveKit AI Calling Server", lifespan=lifespan)


class TokenRequest(BaseModel):
    room: Optional[str] = None
    identity: Optional[str] = None


def _ensure_agent_in_room(room_name: str) -> None:
    existing = _active_rooms.get(room_name)
    if existing and not existing.done():
        return

    session = LiveKitCallSession(room_name=room_name, runtime=get_runtime())
    task = asyncio.create_task(session.run())
    _active_rooms[room_name] = task
    task.add_done_callback(lambda _: _active_rooms.pop(room_name, None))


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "active_calls": len(_active_rooms)}


@app.post("/token")
async def join_call_token(body: TokenRequest) -> dict:
    lk_url = os.getenv("LIVEKIT_URL", "").strip()
    if not lk_url:
        raise HTTPException(status_code=400, detail="LIVEKIT_URL is not set")

    room_name = (body.room or f"support-{uuid.uuid4().hex[:8]}").strip()
    identity = (body.identity or f"caller-{uuid.uuid4().hex[:6]}").strip()

    try:
        token = create_livekit_token(room_name=room_name, identity=identity)
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    _ensure_agent_in_room(room_name)
    return {"url": lk_url, "token": token, "room": room_name, "identity": identity}


_CALL_UI_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>VoiceBot — LiveKit AI Call</title>
  <script src="https://cdn.jsdelivr.net/npm/livekit-client/dist/livekit-client.umd.min.js"></script>
  <style>
    body { font-family: system-ui, sans-serif; background: #0f172a; color: #f8fafc;
           display: grid; place-items: center; min-height: 100vh; margin: 0; }
    .card { background: #1e293b; padding: 2rem; border-radius: 16px; width: 340px;
            text-align: center; box-shadow: 0 20px 40px rgba(0,0,0,.4); }
    h2 { margin: 0 0 .5rem; }
    p { color: #94a3b8; font-size: .95rem; min-height: 1.4em; }
    button { width: 100%; padding: .9rem; border: 0; border-radius: 10px;
             font-size: 1rem; font-weight: 600; cursor: pointer; margin-top: 1rem; }
    #btn.start { background: #22c55e; color: #052e16; }
    #btn.stop { background: #ef4444; color: #fff; }
  </style>
</head>
<body>
  <div class="card">
    <h2>Support Voice AI</h2>
    <p id="status">Ready to call</p>
    <button id="btn" class="start">Start Call</button>
  </div>
  <script>
    const btn = document.getElementById("btn");
    const status = document.getElementById("status");
    let room = null;

    btn.onclick = async () => {
      if (room) {
        await room.disconnect();
        room = null;
        btn.textContent = "Start Call";
        btn.className = "start";
        status.textContent = "Call ended";
        return;
      }

      btn.disabled = true;
      status.textContent = "Connecting...";
      try {
        const res = await fetch("/token", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({})
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Failed to get token");

        room = new LivekitClient.Room();
        room.on(LivekitClient.RoomEvent.TrackSubscribed, (track) => {
          if (track.kind === "audio") {
            const el = track.attach();
            el.autoplay = true;
            document.body.appendChild(el);
          }
        });
        room.on(LivekitClient.RoomEvent.Disconnected, () => {
          room = null;
          btn.textContent = "Start Call";
          btn.className = "start";
          status.textContent = "Disconnected";
        });

        await room.connect(data.url, data.token);
        await room.startAudio();
        await room.localParticipant.setMicrophoneEnabled(true);

        btn.textContent = "End Call";
        btn.className = "stop";
        status.textContent = "Connected — speak now";
      } catch (err) {
        status.textContent = "Error: " + err.message;
      } finally {
        btn.disabled = false;
      }
    };
  </script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
@app.get("/call-ui", response_class=HTMLResponse)
async def call_ui() -> str:
    return _CALL_UI_HTML


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("voice_server:app", host="0.0.0.0", port=8000, reload=False)
