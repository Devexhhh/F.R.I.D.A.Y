"""
Start FRIDAY automatically at login (in tray mode, no console window).

  Windows — a small .vbs launcher in the Startup folder
  Linux   — an XDG autostart .desktop entry
  macOS   — a LaunchAgent plist
"""

import os
import shutil
import sys
from pathlib import Path

from friday.config import PROJECT_ROOT

NAME = "FRIDAY"


def _uv() -> str:
    uv = shutil.which("uv")
    if not uv:
        raise RuntimeError("Couldn't find 'uv' on PATH. Install it first: https://docs.astral.sh/uv/")
    return uv


def _target() -> Path:
    if sys.platform == "win32":
        return Path(os.environ["APPDATA"]) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup" / f"{NAME}.vbs"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "LaunchAgents" / "com.friday.assistant.plist"
    return Path.home() / ".config" / "autostart" / "friday.desktop"


def launcher_text(uv: str, project: Path) -> str:
    if sys.platform == "win32":
        q = lambda s: str(s).replace('"', '""')  # VBScript string escaping
        return (  # write_text turns \n into \r\n on Windows
            "' Starts F.R.I.D.A.Y. in the system tray at login. Remove with: uv run friday_voice --uninstall-startup\n"
            'Set sh = CreateObject("WScript.Shell")\n'
            f'sh.CurrentDirectory = "{q(project)}"\n'
            f'sh.Run """{q(uv)}"" run friday_voice --tray", 0, False\n'
        )
    if sys.platform == "darwin":
        return f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>com.friday.assistant</string>
  <key>ProgramArguments</key><array><string>{uv}</string><string>run</string><string>friday_voice</string><string>--tray</string></array>
  <key>WorkingDirectory</key><string>{project}</string>
  <key>RunAtLoad</key><true/>
</dict></plist>
"""
    return f"""[Desktop Entry]
Type=Application
Name=F.R.I.D.A.Y.
Exec=sh -c 'cd "{project}" && "{uv}" run friday_voice --tray'
X-GNOME-Autostart-enabled=true
"""


def install(target: Path | None = None) -> str:
    target = target or _target()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(launcher_text(_uv(), PROJECT_ROOT), encoding="utf-8")
    return f"FRIDAY will start in the system tray when you log in.\n  Launcher: {target}"


def uninstall(target: Path | None = None) -> str:
    target = target or _target()
    if target.exists():
        target.unlink()
        return f"Removed the auto-start entry ({target})."
    return "FRIDAY wasn't set to start at login."
