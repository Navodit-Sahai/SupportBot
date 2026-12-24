"""FastAPI server for Twilio Voice AI calling (inbound + outbound).

Usage:
    uvicorn twilio_server:app --host 0.0.0.0 --port 8000
    python twilio_server.py --call +15551234567
"""
from __future__ import annotations

import argparse
import os
from contextlib import asynccontextmanager
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import Response
from pydantic import BaseModel
from twilio.rest import Client as TwilioClient
from twilio.twiml.voice_response import Connect, VoiceResponse

from src.voice.twilio_bridge import TwilioCallSession, VoiceRuntime

load_dotenv()

_runtime: Optional[VoiceRuntime] = None


def get_runtime() -> VoiceRuntime:
    global _runtime
    if _runtime is None:
        _runtime = VoiceRuntime()
    return _runtime


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_runtime()
    yield


app = FastAPI(title="VoiceBot Twilio AI Calling Server", lifespan=lifespan)


class OutboundCallRequest(BaseModel):
    to: str


def _public_ws_url(request: Request) -> str:
    public_url = os.getenv("PUBLIC_URL", "").strip().rstrip("/")
    if public_url:
        ws_base = public_url.replace("https://", "wss://").replace("http://", "ws://")
        return f"{ws_base}/media-stream"
    host = request.headers.get("host", "localhost:8000")
    scheme = "wss" if request.url.scheme == "https" else "ws"
    return f"{scheme}://{host}/media-stream"


def place_outbound_call(to_number: str) -> str:
    account_sid = os.getenv("TWILIO_ACCOUNT_SID", "").strip()
    auth_token = os.getenv("TWILIO_AUTH_TOKEN", "").strip()
    from_number = os.getenv("TWILIO_PHONE_NUMBER", "").strip()
    public_url = os.getenv("PUBLIC_URL", "").strip().rstrip("/")

    missing = [
        name
        for name, val in (
            ("TWILIO_ACCOUNT_SID", account_sid),
            ("TWILIO_AUTH_TOKEN", auth_token),
            ("TWILIO_PHONE_NUMBER", from_number),
            ("PUBLIC_URL", public_url),
        )
        if not val
    ]
    if missing:
        raise RuntimeError(f"Missing required environment variables: {', '.join(missing)}")

    client = TwilioClient(account_sid, auth_token)
    call = client.calls.create(
        to=to_number,
        from_=from_number,
        url=f"{public_url}/twiml",
    )
    return call.sid


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@app.api_route("/twiml", methods=["GET", "POST"])
async def twiml_webhook(request: Request) -> Response:
    vr = VoiceResponse()
    connect = Connect()
    connect.stream(url=_public_ws_url(request))
    vr.append(connect)
    return Response(content=str(vr), media_type="application/xml")


@app.post("/call")
async def outbound_call_endpoint(body: OutboundCallRequest) -> dict:
    try:
        call_sid = place_outbound_call(body.to)
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"call_sid": call_sid, "to": body.to}


@app.websocket("/media-stream")
async def media_stream(ws: WebSocket) -> None:
    await ws.accept()
    session = TwilioCallSession(ws=ws, runtime=get_runtime())
    try:
        await session.run()
    except WebSocketDisconnect:
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="VoiceBot Twilio AI Calling CLI")
    parser.add_argument("--call", help="Place an outbound AI call to this E.164 phone number")
    args = parser.parse_args()

    if args.call:
        sid = place_outbound_call(args.call)
        print(f"Outbound call initiated: {sid}")
    else:
        import uvicorn

        uvicorn.run("twilio_server:app", host="0.0.0.0", port=8000, reload=False)
