"""
Local text-to-speech.

  kokoro  — natural neural voice (Kokoro-82M via ONNX). Model files (~115 MB with
            the int8 model) download once into models/kokoro.
  system  — the operating system's built-in voice (pyttsx3: SAPI5 on Windows).
            Zero downloads, more robotic.
  none    — text only.

Speech runs on a background thread so FRIDAY can start talking while the LLM is
still writing the rest of the answer.
"""

import logging
import queue
import re
import threading
from pathlib import Path

import httpx

from friday.config import Config

log = logging.getLogger("friday.tts")

KOKORO_RELEASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
KOKORO_VOICES_FILE = "voices-v1.0.bin"


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  downloading {dest.name} (one-time) ...", flush=True)
    with httpx.stream("GET", url, follow_redirects=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        done = 0
        with open(tmp, "wb") as f:
            for chunk in r.iter_bytes(1 << 20):
                f.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r  {done / 1e6:6.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    print()
    tmp.replace(dest)


class _Engine:
    def speak(self, text: str) -> None:  # blocking
        raise NotImplementedError


class KokoroEngine(_Engine):
    def __init__(self, cfg: Config):
        from kokoro_onnx import Kokoro

        folder = cfg.MODELS_DIR / "kokoro"
        model, voices = folder / cfg.KOKORO_MODEL, folder / KOKORO_VOICES_FILE
        for path in (model, voices):
            if not path.exists():
                _download(KOKORO_RELEASE + path.name, path)
        self.kokoro = Kokoro(str(model), str(voices))
        self.voice, self.lang, self.speed = cfg.KOKORO_VOICE, cfg.KOKORO_LANG, cfg.TTS_SPEED

    def speak(self, text: str) -> None:
        import sounddevice as sd

        samples, sample_rate = self.kokoro.create(text, voice=self.voice, speed=self.speed, lang=self.lang)
        sd.play(samples, sample_rate)
        sd.wait()


class SystemEngine(_Engine):
    """pyttsx3 must be created and used on the same thread, so this is built lazily by the worker."""

    def __init__(self, cfg: Config):
        self.rate_scale = cfg.TTS_SPEED
        self._engine = None

    def speak(self, text: str) -> None:
        if self._engine is None:
            import pyttsx3

            self._engine = pyttsx3.init()
            self._engine.setProperty("rate", int(self._engine.getProperty("rate") * self.rate_scale))
            for v in self._engine.getProperty("voices"):  # prefer a female voice, like FRIDAY
                if any(n in v.name.lower() for n in ("zira", "hazel", "female", "susan")):
                    self._engine.setProperty("voice", v.id)
                    break
        self._engine.say(text)
        self._engine.runAndWait()


class SilentEngine(_Engine):
    def speak(self, text: str) -> None:
        pass


_MARKDOWN_RE = re.compile(r"[*_#`>\[\]]|https?://\S+")


def clean_for_speech(text: str) -> str:
    text = text.replace("°C", " degrees").replace("°F", " degrees Fahrenheit").replace("°", " degrees")
    return re.sub(r"\s+", " ", _MARKDOWN_RE.sub("", text)).strip()


class Speaker:
    """Queue sentences with say(); wait() blocks until everything has been spoken."""

    def __init__(self, cfg: Config):
        engine_name = cfg.TTS_ENGINE.lower()
        self.engine: _Engine
        if engine_name == "kokoro":
            try:
                self.engine = KokoroEngine(cfg)
            except Exception as exc:
                log.warning("Kokoro TTS unavailable (%s). Falling back to the system voice.", exc)
                print(f"  Kokoro TTS unavailable ({exc}); using the system voice instead.")
                self.engine = SystemEngine(cfg)
        elif engine_name == "system":
            self.engine = SystemEngine(cfg)
        else:
            self.engine = SilentEngine()

        self._queue: queue.Queue[str] = queue.Queue()
        threading.Thread(target=self._run, daemon=True, name="friday-tts").start()

    def _run(self) -> None:
        while True:
            text = self._queue.get()
            try:
                self.engine.speak(text)
            except Exception as exc:
                log.error("TTS failed: %s", exc)
            finally:
                self._queue.task_done()

    def say(self, text: str) -> None:
        text = clean_for_speech(text)
        if text:
            self._queue.put(text)

    def wait(self) -> None:
        self._queue.join()
