"""
PC control — open apps, volume, media keys, lock screen, screenshots.
Fully supported on Windows; macOS/Linux get best-effort fallbacks.
"""

import difflib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from typing import Literal

from friday.config import config

IS_WINDOWS = sys.platform == "win32"
NO_WINDOW = 0x08000000 if IS_WINDOWS else 0  # CREATE_NO_WINDOW

# Spoken names -> Start-menu names (or direct commands)
ALIASES = {
    "vs code": "Visual Studio Code", "vscode": "Visual Studio Code", "code": "Visual Studio Code",
    "chrome": "Google Chrome", "google chrome": "Google Chrome", "edge": "Microsoft Edge",
    "browser": "Microsoft Edge", "word": "Word", "excel": "Excel", "powerpoint": "PowerPoint",
    "terminal": "Terminal", "command prompt": "Command Prompt", "cmd": "Command Prompt",
    "calculator": "Calculator", "notepad": "Notepad", "paint": "Paint", "camera": "Camera",
    "task manager": "Task Manager", "whatsapp": "WhatsApp", "spotify": "Spotify",
}
DIRECT = {  # things that aren't Start-menu apps
    "file explorer": "explorer.exe", "explorer": "explorer.exe", "files": "explorer.exe",
    "settings": "ms-settings:", "control panel": "control.exe",
}

_start_apps: list[dict] | None = None


def _windows_start_apps(refresh: bool = False) -> list[dict]:
    global _start_apps
    if _start_apps is None or refresh:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "Get-StartApps | Select-Object Name, AppID | ConvertTo-Json -Compress"],
            capture_output=True, text=True, timeout=20, creationflags=NO_WINDOW,
        ).stdout.strip()
        data = json.loads(out) if out else []
        _start_apps = data if isinstance(data, list) else [data]
    return _start_apps


def _best_match(name: str, apps: list[dict]) -> dict | None:
    target = name.lower().strip()
    names = {a["Name"].lower(): a for a in apps if a.get("Name")}
    if target in names:
        return names[target]
    starts = [n for n in names if n.startswith(target)]
    if starts:
        return names[min(starts, key=len)]
    contains = [n for n in names if target in n.split() or f" {target}" in n or target in n]
    if contains:
        return names[min(contains, key=len)]
    close = difflib.get_close_matches(target, list(names), n=1, cutoff=0.75)
    return names[close[0]] if close else None


def open_application(name: str) -> str:
    spoken = name.lower().strip().removesuffix(" app").strip()
    if spoken in DIRECT:
        target = DIRECT[spoken]
        if IS_WINDOWS:
            os.startfile(target) if target.endswith(":") else subprocess.Popen([target], creationflags=NO_WINDOW)
            return f"Opened {name}."
    wanted = ALIASES.get(spoken, name)

    if IS_WINDOWS:
        for refresh in (False, True):
            app = _best_match(wanted, _windows_start_apps(refresh))
            if app:
                subprocess.Popen(["explorer.exe", f"shell:AppsFolder\\{app['AppID']}"], creationflags=NO_WINDOW)
                return f"Opened {app['Name']}."
        exe = shutil.which(spoken.replace(" ", ""))
        if exe:
            subprocess.Popen([exe], creationflags=NO_WINDOW)
            return f"Opened {name}."
        return f"I couldn't find an app called '{name}' on this PC."
    if sys.platform == "darwin":
        result = subprocess.run(["open", "-a", wanted], capture_output=True, text=True)
        return f"Opened {wanted}." if result.returncode == 0 else f"I couldn't find an app called '{name}'."
    exe = shutil.which(spoken.replace(" ", "-")) or shutil.which(spoken.replace(" ", ""))
    if exe:
        subprocess.Popen([exe], start_new_session=True)
        return f"Opened {name}."
    return f"I couldn't find an app called '{name}'."


# --- Volume ---------------------------------------------------------------------

def _endpoint():
    import comtypes
    from pycaw.pycaw import AudioUtilities
    try:
        comtypes.CoInitialize()
    except OSError:
        pass  # already initialised on this thread
    return AudioUtilities.GetSpeakers().EndpointVolume


def volume(action: str, value: int = 10) -> str:
    if not IS_WINDOWS:
        return "Volume control is only supported on Windows right now."
    ev = _endpoint()
    current = round(ev.GetMasterVolumeLevelScalar() * 100)
    if action == "get":
        return f"Volume is at {current}%{' (muted)' if ev.GetMute() else ''}."
    if action == "mute":
        ev.SetMute(1, None)
        return "Audio muted."
    if action == "unmute":
        ev.SetMute(0, None)
        return f"Audio unmuted, volume {current}%."
    if action == "set":
        level = value
    elif action == "up":
        level = current + abs(value)
    elif action == "down":
        level = current - abs(value)
    else:
        return f"Unknown volume action '{action}'."
    level = max(0, min(100, int(level)))
    ev.SetMasterVolumeLevelScalar(level / 100, None)
    if level > 0 and ev.GetMute():
        ev.SetMute(0, None)
    return f"Volume set to {level}%."


# --- Media keys / lock / screenshot -----------------------------------------------

_MEDIA_KEYS = {"play_pause": 0xB3, "next": 0xB0, "previous": 0xB1, "stop": 0xB2}


def media_key(action: str) -> str:
    if not IS_WINDOWS:
        if shutil.which("playerctl"):
            cmd = {"play_pause": "play-pause", "next": "next", "previous": "previous", "stop": "stop"}[action]
            subprocess.run(["playerctl", cmd])
            return f"Media: {action.replace('_', '/')}."
        return "Media control is only supported on Windows (or Linux with playerctl)."
    import ctypes
    vk = _MEDIA_KEYS[action]
    ctypes.windll.user32.keybd_event(vk, 0, 0, 0)       # key down
    ctypes.windll.user32.keybd_event(vk, 0, 2, 0)       # KEYEVENTF_KEYUP
    return f"Media: {action.replace('_', '/')}."


def screenshot_image():
    from PIL import ImageGrab
    return ImageGrab.grab(all_screens=True)


def save_screenshot() -> str:
    config.SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
    path = config.SCREENSHOT_DIR / f"screenshot_{datetime.now():%Y-%m-%d_%H-%M-%S}.png"
    screenshot_image().save(path)
    return str(path)


def register(mcp):

    @mcp.tool()
    def open_app(name: str) -> str:
        """Open an application on this computer by name, e.g. 'Spotify', 'VS Code', 'Calculator', 'File Explorer', 'Settings'."""
        try:
            return open_application(name)
        except Exception as exc:
            return f"Couldn't open {name}: {exc}"

    @mcp.tool()
    def volume_control(action: Literal["set", "up", "down", "mute", "unmute", "get"], value: int | str = 10) -> str:
        """Control the computer's speaker volume. action 'set' uses value as the percent (0-100); 'up'/'down' change it by value percent."""
        try:
            number = int(float(str(value).strip().rstrip("%")))
        except ValueError:
            number = 10  # models sometimes send placeholders like "" for actions that don't need a value
        try:
            return volume(action, number)
        except Exception as exc:
            return f"Volume control failed: {exc}"

    @mcp.tool()
    def media_control(action: Literal["play_pause", "next", "previous", "stop"]) -> str:
        """Control whatever music or video is playing (Spotify, YouTube, ...): play/pause, next track, previous track, stop."""
        return media_key(action)

    @mcp.tool()
    def lock_screen() -> str:
        """Lock the computer screen. Only use when the user explicitly asks to lock the PC."""
        if IS_WINDOWS:
            import ctypes
            time.sleep(1.5)  # let FRIDAY finish speaking first
            ctypes.windll.user32.LockWorkStation()
            return "Screen locked."
        return "Locking the screen is only supported on Windows right now."

    @mcp.tool()
    def take_screenshot() -> str:
        """Take a screenshot of the whole screen and save it to the Pictures/FRIDAY folder."""
        try:
            return f"Screenshot saved to {save_screenshot()}"
        except Exception as exc:
            return f"Screenshot failed: {exc}"
