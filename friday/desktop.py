"""
Desktop-app mode (`uv run friday_voice --app`, which FRIDAY.exe runs): the HUD in its own window
instead of a browser tab.

The window is a WebView2 control (the Edge engine that ships with Windows), so there's no browser
with tabs, extensions and history running beside it. Closing the window minimizes it to the
taskbar; FRIDAY keeps running. Quit from the tray icon. As in tray mode, "goodbye" only puts
her to sleep.

pywebview needs the main thread, so FRIDAY's asyncio loop runs on a worker thread here.
"""

import asyncio
import contextlib
import json
import logging
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request

from friday.config import config

log = logging.getLogger(__name__)
TITLE = "F.R.I.D.A.Y."
APP_ID = "Friday.LocalAssistant"  # own taskbar group instead of Python's

PARK_AFTER = 20  # seconds minimized before the HUD page is swapped for a blank one to free its memory
PARKED_HTML = "<!doctype html><html><body style='margin:0;background:#05090d'></body></html>"
LOADING_HTML = """<!doctype html><html><body style="margin:0;height:100vh;display:grid;place-items:center;
background:#05090d;color:#ffb547;font:14px Consolas,monospace;letter-spacing:.2em">BOOTING F.R.I.D.A.Y.</body></html>"""


def hud_url() -> str:
    return f"http://127.0.0.1:{config.HUD_PORT}/"


def message_box(text: str, error: bool = True) -> None:
    """A Windows message box: app mode has no console to print to."""
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.user32.MessageBoxW(0, text, TITLE, 0x10 if error else 0x40)


def icon_path():
    """The app icon as a .ico file, made in the data folder from the HUD's icon.png (remade when that changes)."""
    from friday.tray import ICON_PNG, app_icon
    path = config.DATA_DIR / "friday.ico"
    if not path.exists() or (ICON_PNG.exists() and ICON_PNG.stat().st_mtime > path.stat().st_mtime):
        config.DATA_DIR.mkdir(parents=True, exist_ok=True)
        app_icon(256).save(path, sizes=[(16, 16), (20, 20), (24, 24), (32, 32), (40, 40), (48, 48), (64, 64), (256, 256)])
    return path


def ask_running_copy_to_show() -> str:
    """Another FRIDAY holds the lock: ask it to bring its window up. Returns 'shown', 'no-window' or 'unreachable'."""
    if sys.platform == "win32":  # let the running copy take the foreground (we got it from the user's click)
        import ctypes
        with contextlib.suppress(Exception):
            ctypes.windll.user32.AllowSetForegroundWindow(-1)
    req = urllib.request.Request(hud_url() + "api/app/show", data=b"", method="POST",
                                 headers={"x-friday-app": "show"})
    try:
        with urllib.request.urlopen(req, timeout=3) as resp:
            return "shown" if json.load(resp).get("ok") else "no-window"
    except urllib.error.HTTPError:
        return "no-window"
    except (urllib.error.URLError, OSError, ValueError):
        return "unreachable"


def _hud_up(timeout: float, alive) -> bool:
    end = time.time() + timeout
    while time.time() < end and alive():
        with contextlib.suppress(Exception):
            with urllib.request.urlopen(hud_url() + "api/status", timeout=1) as resp:
                if resp.status == 200:
                    return True
        time.sleep(0.25)
    return False


def _set_window_icon(window) -> None:
    """pywebview only sets icons on Linux; on Windows set the WinForms form's icon ourselves."""
    try:
        import clr  # noqa: F401  (pythonnet, loaded by pywebview)
        from System import Action
        from System.Drawing import Icon
        form = window.native
        icon = Icon(str(icon_path()))
        form.Invoke(Action(lambda: setattr(form, "Icon", icon)))
    except Exception:  # cosmetic only
        log.debug("couldn't set the window icon", exc_info=True)


def run(friday) -> int:
    """Show the HUD window on this (main) thread and run FRIDAY beside it. Returns the exit code."""
    import webview

    if sys.platform == "win32":
        import ctypes
        with contextlib.suppress(Exception):
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_ID)

    code = {"value": 0}
    quitting = threading.Event()
    window = webview.create_window(TITLE, html=LOADING_HTML, width=1440, height=900, min_size=(900, 600),
                                   background_color="#05090d", maximized=True)
    view = {"minimized": False, "parked": False, "ready": False, "timer": None}
    lock = threading.Lock()

    def park() -> None:
        """Still minimized: drop the HUD page (its animations, charts and their memory) until it's shown again."""
        with lock:
            if not (view["minimized"] and view["ready"]) or view["parked"]:
                return
            view["parked"] = True
        with contextlib.suppress(Exception):
            window.load_html(PARKED_HTML)

    def on_minimized() -> None:
        with lock:
            view["minimized"] = True
            if view["timer"]:
                view["timer"].cancel()
            view["timer"] = threading.Timer(PARK_AFTER, park)
            view["timer"].daemon = True
            view["timer"].start()

    def really_minimized() -> bool:
        """pywebview also fires 'restored' when a page loads into a minimized window; ask Windows instead."""
        try:
            import ctypes
            return bool(ctypes.windll.user32.IsIconic(window.native.Handle.ToInt64()))
        except Exception:
            return False

    def on_unminimized(*_) -> None:
        if really_minimized():
            return
        with lock:
            view["minimized"] = False
            if view["timer"]:
                view["timer"].cancel()
            reload, view["parked"] = view["parked"], False
        if reload and not quitting.is_set():
            with contextlib.suppress(Exception):
                window.load_url(hud_url())  # the HUD replays recent activity when it reconnects

    def show() -> None:
        try:  # SW_RESTORE brings a minimized window back maximized if it was maximized
            import ctypes
            hwnd = window.native.Handle.ToInt64()
            ctypes.windll.user32.ShowWindow(hwnd, 9)
            ctypes.windll.user32.SetForegroundWindow(hwnd)
        except Exception:
            with contextlib.suppress(Exception):
                window.show()
                window.restore()
        on_unminimized()

    window.events.minimized += on_minimized
    window.events.restored += on_unminimized
    window.events.maximized += on_unminimized

    def on_closing():
        if quitting.is_set():
            return True
        window.minimize()  # the X button minimizes; quit from the tray icon
        return False

    window.events.closing += on_closing
    window.events.shown += lambda: _set_window_icon(window)
    friday.show_window = show

    def backend() -> None:
        try:
            asyncio.run(friday.run())
            print("FRIDAY offline.")
        except RuntimeError as exc:
            print(f"! {exc}")
            code["value"] = 1
            message_box(f"FRIDAY stopped:\n\n{exc}")
        except Exception:
            traceback.print_exc()
            code["value"] = 1
            message_box("FRIDAY stopped because of an error. Details are in data\\friday.log.")
        finally:
            quitting.set()
            with contextlib.suppress(Exception):
                window.destroy()

    worker = threading.Thread(target=backend, daemon=True, name="friday-core")

    def after_start() -> None:
        worker.start()
        if _hud_up(60, worker.is_alive):
            window.load_url(hud_url())
            view["ready"] = True

    webview.start(after_start, private_mode=False, storage_path=str(config.DATA_DIR / "webview"))
    # The window is gone (Windows shutting down, say): stop FRIDAY too.
    if worker.is_alive():
        friday.submit("quit", "")
        worker.join(10)
    return code["value"]
