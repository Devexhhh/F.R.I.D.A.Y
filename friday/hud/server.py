"""
HUD dashboard — a local web page (http://127.0.0.1:7777) that shows FRIDAY's
state, the live conversation and tool activity, and lets you type commands.

Security: binds to 127.0.0.1 only, rejects requests whose Host header isn't
localhost (DNS-rebinding), and requires a per-run token for sending commands,
so other websites open in your browser can't drive FRIDAY.
"""

import asyncio
import collections
import contextlib
import json
import secrets
import shutil
import socket
import subprocess
import threading
import time
import webbrowser
from pathlib import Path

from friday.config import config
from friday.events import bus

STATIC = Path(__file__).parent / "static"
FONTS = {f.name: f for f in (STATIC / "fonts").glob("*.woff2")}
VENDOR = {f.name: f for f in (STATIC / "vendor").glob("*.js")}   # Motion (motion.dev, MIT), bundled for offline use
STARTED = time.time()


def _groups() -> dict:
    from friday.router import GROUPS
    groups = {g: list(names) for g, (names, _) in GROUPS.items()}
    groups["memory"] = groups.pop("remember", []) + groups.get("memory", [])
    return groups


def _gpu() -> dict | None:
    """NVIDIA GPU load and memory via nvidia-smi, or None."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run(
            [exe, "--query-gpu=name,utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=3, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).stdout.strip().splitlines()
        name, util, used, total = [x.strip() for x in out[0].split(",")]
        return {"name": name.replace("NVIDIA GeForce ", ""), "load": float(util),
                "mem_used": float(used) / 1024, "mem_total": float(total) / 1024}
    except Exception:
        return None


# --- live system samples (for the load chart) ------------------------------------------
HISTORY: collections.deque = collections.deque(maxlen=144)   # 12 minutes at one sample / 5 s
_latest: dict = {}
_sampler_lock = threading.Lock()


def _sample() -> dict:
    import psutil

    mem = psutil.virtual_memory()
    battery = psutil.sensors_battery()
    gpu = _gpu()
    return {
        "t": time.time(),
        "cpu": psutil.cpu_percent(interval=None),
        "ram": mem.percent, "ram_used": mem.used / 1e9, "ram_total": mem.total / 1e9,
        "threads": psutil.cpu_count(),
        "battery": None if battery is None else {"percent": battery.percent, "plugged": bool(battery.power_plugged)},
        "gpu": gpu,
    }


def start_sampler() -> None:
    """Sample CPU / memory / GPU every 5 s in the background, while FRIDAY runs."""
    with _sampler_lock:
        if _latest:
            return
        import psutil
        psutil.cpu_percent(interval=None)  # prime: the first reading is always 0
        _latest.update(_sample())

    def loop():
        while True:
            time.sleep(5)
            try:
                s = _sample()
                _latest.update(s)
                HISTORY.append({"t": s["t"], "cpu": s["cpu"], "ram": s["ram"],
                                "gpu": s["gpu"]["load"] if s["gpu"] else None})
            except Exception:
                pass

    threading.Thread(target=loop, name="hud-sampler", daemon=True).start()


# --- Ollama: which models are loaded, and which are installed -------------------------------
_tags_cache = {"at": 0.0, "names": set()}


def _ollama(path: str) -> dict:
    import httpx
    return httpx.get(f"{config.OLLAMA_HOST.rstrip('/')}{path}", timeout=1.5).json()


def _installed() -> set[str]:
    if time.time() - _tags_cache["at"] > 60:
        try:
            names = {m["name"] for m in _ollama("/api/tags").get("models", [])}
            _tags_cache.update(at=time.time(), names=names | {n.removesuffix(":latest") for n in names})
        except Exception:
            _tags_cache["at"] = time.time() - 50  # retry in ~10 s
    return _tags_cache["names"]


def _loaded_models() -> list[dict] | None:
    from datetime import datetime
    try:
        models = _ollama("/api/ps").get("models", [])
    except Exception:
        return None
    out = []
    for m in models:
        size = m.get("size") or 1
        try:
            expires = datetime.fromisoformat(m["expires_at"]).timestamp()
        except Exception:
            expires = None
        out.append({"name": m["name"].removesuffix(":latest"), "size_gb": size / 1e9,
                    "gpu_share": round(100 * (m.get("size_vram") or 0) / size), "expires": expires})
    return out


def overview(friday) -> dict:
    """Live numbers for the HUD panels (runs in a worker thread)."""
    from friday import reminders
    from friday.tools.productivity import memory, open_todos

    if not _latest:
        start_sampler()
    try:
        memories = len(memory().all())
    except Exception:
        memories = None
    installed = _installed()
    return {
        "system": dict(_latest),
        "history": list(HISTORY),
        "models": _loaded_models(),
        "ready": {"vision": config.VISION_MODEL in installed, "embed": config.EMBED_MODEL in installed,
                  "ollama": bool(installed)},
        "reminders": [{"id": r["id"], "message": r["message"], "kind": r["kind"], "due": r["due"]}
                      for r in reminders.pending()[:20]],
        "todos": [{"id": t["id"], "text": t["text"], "created": t.get("created")} for t in open_todos()[:30]],
        "memories": memories,
        "uptime": time.time() - STARTED,
    }


def _midnight() -> float:
    from datetime import datetime
    return datetime.now().replace(hour=0, minute=0, second=0, microsecond=0).timestamp()


def schedules_data() -> dict:
    """Schedules page: every pending reminder, today's journal (for the timeline) and the last 24 hours."""
    from friday import activity, reminders
    now = time.time()
    day = activity.journal(since=now - 86400)
    return {
        "now": now,
        "midnight": _midnight(),
        "reminders": [{"id": r["id"], "message": r["message"], "kind": r["kind"], "due": r["due"],
                       "created": r.get("created")} for r in reminders.pending()[:60]],
        "journal": day,
    }


def usage_data() -> dict:
    """Usage page: per-day counters, the models in memory and the GPU."""
    from friday import activity
    data = activity.usage()
    return {
        "days": data.get("days", {}),
        "last_prompt_tokens": data.get("last_prompt_tokens", 0),
        "num_ctx": config.OLLAMA_NUM_CTX,
        "model": config.OLLAMA_MODEL.removesuffix(":latest"),
        "models": _loaded_models(),
        "system": dict(_latest),
    }


def tasks_data() -> dict:
    """Tasks page: the whole to-do list (done items from the last 7 days) and pending reminders."""
    from friday import reminders
    from friday.tools.productivity import all_todos
    week = time.time() - 7 * 86400
    todos = [t for t in all_todos() if not t["done"] or (t.get("completed") or 0) >= week]
    return {
        "now": time.time(),
        "midnight": _midnight(),
        "todos": [{"id": t["id"], "text": t["text"], "done": t["done"], "created": t.get("created"),
                   "completed": t.get("completed")} for t in todos],
        "reminders": [{"message": r["message"], "due": r["due"], "kind": r["kind"]} for r in reminders.pending()],
    }


def memory_list() -> list[dict]:
    from friday.tools.productivity import memory
    return [{"text": m.text, "created": m.created} for m in reversed(memory().all())]


def notes_list() -> list[str]:
    from friday.storage import data_path
    path = data_path("notes.md")
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    return [line for line in lines if line.strip()][-200:][::-1]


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
        stt = getattr(friday, "stt", None)
        engine = type(getattr(getattr(friday, "speaker", None), "engine", None)).__name__
        return JSONResponse({
            "model": getattr(getattr(friday, "brain", None), "model", None) or config.OLLAMA_MODEL,
            "stt": f"{stt.model_name} on {stt.device.upper()}" if stt else None,
            "tts": {"KokoroEngine": "Kokoro", "SystemEngine": "Windows voice"}.get(engine, "Off"),
            "vision": config.VISION_MODEL,
            "embed": config.EMBED_MODEL,
            "tools": len(getattr(getattr(friday, "brain", None), "tools", None) or []),
            "groups": _groups(),
            "city": config.HOME_CITY,
            "voice": not friday.args.text,
            "wake_word": config.WAKE_WORD and not friday.args.text,
            "language": "English + Hindi" if config.multilingual else "English",
            "state": bus.state,
        })

    def authorised(request) -> bool:
        return host_ok(request) and request.headers.get("x-friday-token") == token

    async def overview_route(request):
        if not authorised(request):
            return JSONResponse({"error": "forbidden"}, status_code=403)
        return JSONResponse(await asyncio.to_thread(overview, friday), headers={"Cache-Control": "no-store"})

    async def memory_route(request):
        if not authorised(request):
            return JSONResponse({"error": "forbidden"}, status_code=403)
        return JSONResponse(await asyncio.to_thread(memory_list), headers={"Cache-Control": "no-store"})

    async def notes_route(request):
        if not authorised(request):
            return JSONResponse({"error": "forbidden"}, status_code=403)
        return JSONResponse(await asyncio.to_thread(notes_list), headers={"Cache-Control": "no-store"})

    def page_route(fn):
        async def route(request):
            if not authorised(request):
                return JSONResponse({"error": "forbidden"}, status_code=403)
            return JSONResponse(await asyncio.to_thread(fn), headers={"Cache-Control": "no-store"})
        return route

    async def json_body(request) -> dict | None:
        if "application/json" not in request.headers.get("content-type", ""):
            return None
        try:
            body = await request.json()
        except Exception:
            return None
        return body if isinstance(body, dict) else None

    async def todo_add(request):
        if not authorised(request):
            return JSONResponse({"error": "forbidden"}, status_code=403)
        body = await json_body(request)
        text = " ".join(str((body or {}).get("text", "")).split())[:200]
        if not text:
            return JSONResponse({"error": "expected JSON with text"}, status_code=400)
        from friday.tools.productivity import add_todo_text
        item = await asyncio.to_thread(add_todo_text, text)
        bus.publish("tool", name="add_todo", args={"item": item["text"]})
        return JSONResponse({"ok": True, "id": item["id"]})

    async def reminder_cancel(request):
        if not authorised(request):
            return JSONResponse({"error": "forbidden"}, status_code=403)
        body = await json_body(request)
        rid = str((body or {}).get("id", ""))[:16]
        from friday import reminders
        item = await asyncio.to_thread(lambda: next((r for r in reminders.pending() if r["id"] == rid), None))
        if not rid or not item:
            return JSONResponse({"error": "not found"}, status_code=404)
        await asyncio.to_thread(reminders.cancel, rid)
        bus.publish("tool", name="cancel_reminder", args={"which": item["message"]})
        return JSONResponse({"ok": True})

    async def todo_done(request):
        if not authorised(request):
            return JSONResponse({"error": "forbidden"}, status_code=403)
        if "application/json" not in request.headers.get("content-type", ""):
            return JSONResponse({"error": "expected JSON"}, status_code=415)
        try:
            todo_id = str((await request.json()).get("id", ""))[:32]
        except Exception:
            return JSONResponse({"error": "invalid JSON"}, status_code=400)
        from friday.tools.productivity import complete_todo_id
        item = await asyncio.to_thread(complete_todo_id, todo_id)
        if not item:
            return JSONResponse({"error": "not found"}, status_code=404)
        bus.publish("tool", name="complete_todo", args={"item": item["text"]})
        return JSONResponse({"ok": True, "text": item["text"]})

    async def font(request):
        path = FONTS.get(request.path_params["name"])
        if not host_ok(request) or path is None:
            return Response("Not found", status_code=404)
        return Response(path.read_bytes(), media_type="font/woff2",
                        headers={"Cache-Control": "public, max-age=604800"})

    async def app_icon(request):
        if not host_ok(request) or not (STATIC / "icon.png").exists():
            return Response(status_code=404)
        return Response((STATIC / "icon.png").read_bytes(), media_type="image/png",
                        headers={"Cache-Control": "max-age=86400"})

    async def vendor(request):
        path = VENDOR.get(request.path_params["name"])
        if not host_ok(request) or path is None:
            return Response("Not found", status_code=404)
        return Response(path.read_bytes(), media_type="text/javascript",
                        headers={"Cache-Control": "public, max-age=604800"})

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

    async def app_show(request):
        """A second FRIDAY.exe launch asks this copy to bring its window up. The custom header means a
        web page can't trigger it (browsers won't send it cross-origin without a preflight we refuse)."""
        if not host_ok(request) or request.headers.get("x-friday-app") != "show":
            return JSONResponse({"ok": False}, status_code=403)
        if not friday.show_window:
            return JSONResponse({"ok": False}, status_code=409)
        friday.show_window()
        return JSONResponse({"ok": True})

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
        Route("/api/app/show", app_show, methods=["POST"]),
        Route("/api/overview", overview_route),
        Route("/api/memory", memory_route),
        Route("/api/notes", notes_route),
        Route("/api/todo/done", todo_done, methods=["POST"]),
        Route("/api/todo/add", todo_add, methods=["POST"]),
        Route("/api/reminder/cancel", reminder_cancel, methods=["POST"]),
        Route("/api/schedules", page_route(schedules_data)),
        Route("/api/usage", page_route(usage_data)),
        Route("/api/tasks", page_route(tasks_data)),
        Route("/fonts/{name}", font),
        Route("/vendor/{name}", vendor),
        Route("/icon.png", app_icon),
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
    await asyncio.to_thread(start_sampler)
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
