"""
HUD dashboard — a local web page (http://127.0.0.1:7777) that shows FRIDAY's
state, the live conversation and tool activity, and lets you type commands.

Security: binds to 127.0.0.1 only, rejects requests whose Host header isn't
localhost (DNS-rebinding), and requires a per-run token for sending commands,
so other websites open in your browser can't drive FRIDAY.
"""

import asyncio
import contextlib
import json
import secrets
import socket
import webbrowser
from pathlib import Path

from friday.config import config
from friday.events import bus

STATIC = Path(__file__).parent / "static"


def _port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def create_app(friday, token: str):
    from sse_starlette.sse import EventSourceResponse
    from starlette.applications import Starlette
    from starlette.responses import HTMLResponse, JSONResponse, Response
    from starlette.routing import Route

    allowed_hosts = {f"127.0.0.1:{config.HUD_PORT}", f"localhost:{config.HUD_PORT}"}
    page = (STATIC / "index.html").read_text(encoding="utf-8")

    def host_ok(request) -> bool:
        return request.headers.get("host", "") in allowed_hosts

    async def index(request):
        if not host_ok(request):
            return Response("Forbidden", status_code=403)
        html = (page.replace("__FRIDAY_TOKEN__", token)
                    .replace("__FRIDAY_TITLE__", config.USER_TITLE))
        return HTMLResponse(html, headers={"Cache-Control": "no-store"})

    async def status(request):
        if not host_ok(request):
            return Response("Forbidden", status_code=403)
        return JSONResponse({
            "model": config.OLLAMA_MODEL,
            "voice": not friday.args.text,
            "wake_word": config.WAKE_WORD and not friday.args.text,
            "language": "English + Hindi" if config.multilingual else "English",
            "state": bus.state,
        })

    async def events(request):
        if not host_ok(request):
            return Response("Forbidden", status_code=403)
        q = bus.subscribe()

        async def stream():
            try:
                while True:
                    try:
                        event = await asyncio.wait_for(q.get(), 15)
                    except asyncio.TimeoutError:
                        yield {"event": "ping", "data": "{}"}
                        continue
                    yield {"data": json.dumps(event, ensure_ascii=False)}
            finally:
                bus.unsubscribe(q)

        return EventSourceResponse(stream())

    async def say(request):
        if not host_ok(request) or request.headers.get("x-friday-token") != token:
            return JSONResponse({"error": "forbidden"}, status_code=403)
        if "application/json" not in request.headers.get("content-type", ""):
            return JSONResponse({"error": "expected JSON"}, status_code=415)
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": "invalid JSON"}, status_code=400)
        text = str(body.get("text", "")).strip()[:2000]
        if not text:
            return JSONResponse({"error": "empty"}, status_code=400)
        friday.submit("hud", text)
        return JSONResponse({"ok": True})

    return Starlette(routes=[
        Route("/", index),
        Route("/api/status", status),
        Route("/api/events", events),
        Route("/api/say", say, methods=["POST"]),
    ])


async def start_hud(friday):
    """Start the HUD; returns the uvicorn server (call stop_hud on it) or None."""
    import uvicorn

    if not _port_free(config.HUD_PORT):
        print(f"  ! HUD port {config.HUD_PORT} is busy — HUD disabled (set HUD_PORT in .env).")
        return None

    class QuietServer(uvicorn.Server):
        # Let FRIDAY handle Ctrl+C, not uvicorn.
        def install_signal_handlers(self) -> None:
            pass

        @contextlib.contextmanager
        def capture_signals(self):
            yield

    app = create_app(friday, secrets.token_urlsafe(24))
    server = QuietServer(uvicorn.Config(app, host="127.0.0.1", port=config.HUD_PORT, log_level="warning",
                                        access_log=False, timeout_graceful_shutdown=1))
    server.task = asyncio.create_task(server.serve())
    url = f"http://127.0.0.1:{config.HUD_PORT}/"
    print(f"  HUD    {url}")
    if config.HUD_OPEN and not friday.tray:
        asyncio.get_running_loop().call_later(1.0, webbrowser.open, url)
    return server


async def stop_hud(server) -> None:
    server.should_exit = True
    try:
        await asyncio.wait_for(server.task, 3)
    except (asyncio.TimeoutError, asyncio.CancelledError, Exception):
        server.task.cancel()
