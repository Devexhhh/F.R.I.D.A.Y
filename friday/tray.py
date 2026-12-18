"""
System-tray icon for background mode (`uv run friday_voice --tray`).
Menu: open the HUD, pause/resume listening, quit.
"""

import threading
import webbrowser
from pathlib import Path

from PIL import Image, ImageDraw

from friday.config import config


ICON_PNG = Path(__file__).parent / "hud" / "static" / "icon.png"


def app_icon(size: int = 64) -> Image.Image:
    """FRIDAY's icon (hud/static/icon.png), or the drawn arc reactor if that file is missing."""
    try:
        return Image.open(ICON_PNG).convert("RGBA").resize((size, size), Image.LANCZOS)
    except OSError:
        return arc_reactor_icon(size)


def arc_reactor_icon(size: int = 64) -> Image.Image:
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    c, r = size / 2, size / 2 - 2
    amber, ember, core = (255, 181, 71, 255), (255, 122, 26, 255), (255, 243, 218, 255)  # HUD palette
    d.ellipse((c - r, c - r, c + r, c + r), fill=(6, 16, 25, 255), outline=amber, width=3)
    r2 = r * 0.62
    d.ellipse((c - r2, c - r2, c + r2, c + r2), outline=ember, width=3)
    r3 = r * 0.3
    d.ellipse((c - r3, c - r3, c + r3, c + r3), fill=core)
    return img


def start_tray(friday) -> None:
    import pystray

    hud_url = f"http://127.0.0.1:{config.HUD_PORT}/"

    def open_hud(icon=None, item=None):
        if friday.show_window:  # app mode: its own window, not the browser
            friday.show_window()
        else:
            webbrowser.open(hud_url)

    def toggle(icon, item):
        friday.listening = not friday.listening
        from friday.events import bus
        bus.publish("state", state=friday._idle_state())

    def quit_(icon, item):
        icon.stop()
        friday.submit("quit", "")

    menu = pystray.Menu(
        pystray.MenuItem("Show FRIDAY" if friday.args.app else "Open HUD", open_hud, default=True, enabled=config.HUD),
        pystray.MenuItem("Listening", toggle, checked=lambda item: friday.listening),
        pystray.Menu.SEPARATOR,
        pystray.MenuItem("Quit FRIDAY", quit_),
    )
    icon = pystray.Icon("friday", app_icon(), "F.R.I.D.A.Y.", menu)
    threading.Thread(target=icon.run, daemon=True, name="friday-tray").start()
