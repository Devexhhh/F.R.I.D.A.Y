"""
Build FRIDAY.exe (`uv run friday_voice --make-exe`): a tiny Windows launcher that starts the
desktop app (`uv run friday_voice --app`) with no console window.

It's compiled from a few lines of C# with the compiler that ships with Windows (.NET Framework),
so nothing extra is downloaded. The exe remembers where uv and this project are: rebuild it if you
move the project folder.
"""

import subprocess
import sys
from pathlib import Path

from friday.config import PROJECT_ROOT
from friday.startup import _uv

EXE = PROJECT_ROOT / "FRIDAY.exe"
BUILD = PROJECT_ROOT / "build" / "launcher"

SOURCE = r'''
using System;
using System.Diagnostics;
using System.IO;
using System.Windows.Forms;

[assembly: System.Reflection.AssemblyTitle("F.R.I.D.A.Y.")]
[assembly: System.Reflection.AssemblyProduct("F.R.I.D.A.Y. local assistant")]
[assembly: System.Reflection.AssemblyVersion("1.0.0.0")]

static class Launcher {
    [STAThread]
    static int Main() {
        string uv = @"__UV__";
        string project = @"__PROJECT__";
        if (!Directory.Exists(project)) {
            MessageBox.Show("The FRIDAY project folder isn't at\n" + project + "\n\nRebuild FRIDAY.exe from its new place with:\nuv run friday_voice --make-exe",
                            "F.R.I.D.A.Y.", MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
        if (!File.Exists(uv)) uv = "uv";  // fall back to PATH
        var start = new ProcessStartInfo(uv, "run friday_voice --app") {
            WorkingDirectory = project, UseShellExecute = false, CreateNoWindow = true
        };
        try {
            Process.Start(start);
            return 0;
        } catch (Exception e) {
            MessageBox.Show("Couldn't start FRIDAY: " + e.Message + "\n\nIs uv installed?",
                            "F.R.I.D.A.Y.", MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
    }
}
'''


def _csc() -> Path:
    windir = Path(r"C:\Windows")
    for fw in ("Framework64", "Framework"):
        csc = windir / "Microsoft.NET" / fw / "v4.0.30319" / "csc.exe"
        if csc.exists():
            return csc
    raise RuntimeError("Couldn't find the .NET Framework C# compiler (csc.exe) that ships with Windows.")


def build() -> str:
    if sys.platform != "win32":
        raise RuntimeError("FRIDAY.exe is Windows-only. On other systems run: uv run friday_voice --app")
    from friday.desktop import icon_path

    BUILD.mkdir(parents=True, exist_ok=True)
    source = BUILD / "FRIDAY.cs"
    source.write_text(SOURCE.replace("__UV__", _uv()).replace("__PROJECT__", str(PROJECT_ROOT)), encoding="utf-8")
    out = subprocess.run([str(_csc()), "/nologo", "/target:winexe", "/optimize+",
                          f"/win32icon:{icon_path()}", "/reference:System.Windows.Forms.dll",
                          f"/out:{EXE}", str(source)], capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError("Building FRIDAY.exe failed:\n" + (out.stdout + out.stderr).strip())
    return (f"Built {EXE}\nDouble-click it to start FRIDAY in its own window. Closing the window minimizes it;\n"
            "quit from the tray icon. Right-click the exe > 'Pin to taskbar' or 'Send to > Desktop' for quick access.")
