"""
Local text-to-speech.

  kokoro  — natural neural voice (Kokoro-82M via ONNX). Model files (~115 MB with
            the int8 model) download once into models/kokoro.
  system  — the operating system's built-in voice (pyttsx3: SAPI5 on Windows).
  none    — text only.

Two background threads form a pipeline: one synthesizes the next sentence while
the other plays the current one, so there are no gaps between sentences.
stop() cuts speech off instantly (used when you interrupt FRIDAY).
"""

import logging
import os
import queue
import re
import tempfile
import threading
import time
import wave
from collections import deque
from pathlib import Path
from typing import Callable

import httpx
import numpy as np

from friday.config import Config

log = logging.getLogger("friday.tts")

KOKORO_RELEASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
KOKORO_VOICES_FILE = "voices-v1.0.bin"
DEVANAGARI = re.compile(r"[ऀ-ॿ]")
_SCRIPT_RUNS = re.compile(r"[ऀ-ॿ]+(?:[\s,.!?'\"-]*[ऀ-ॿ]+)*[।]?|[^ऀ-ॿ]+")

Audio = tuple[np.ndarray, int]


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


# --- Engines: text -> (samples, sample_rate) ----------------------------------------

class KokoroEngine:
    def __init__(self, cfg: Config):
        from kokoro_onnx import Kokoro

        folder = cfg.MODELS_DIR / "kokoro"
        model, voices = folder / cfg.KOKORO_MODEL, folder / KOKORO_VOICES_FILE
        for path in (model, voices):
            if not path.exists():
                _download(KOKORO_RELEASE + path.name, path)
        self.kokoro, self.device = self._load(Kokoro, model, voices, cfg.TTS_DEVICE.lower())
        self.multilingual = cfg.multilingual
        self.voice = cfg.KOKORO_VOICE_HINDI if cfg.multilingual else cfg.KOKORO_VOICE
        self.speed = cfg.TTS_SPEED
        available = set(self.kokoro.get_voices())
        if self.voice not in available:
            raise ValueError(f"Kokoro voice '{self.voice}' doesn't exist. Options: {', '.join(sorted(available))}")
        self.render("Ready.")  # warm-up: the first inference is slow, do it before FRIDAY needs to talk

    @staticmethod
    def _load(Kokoro, model: Path, voices: Path, device: str):
        """Run Kokoro on the GPU when possible (much faster than real time), else on the CPU."""
        import onnxruntime as ort

        if device != "cpu" and "CUDAExecutionProvider" in ort.get_available_providers():
            from friday.voice.stt import cuda_available
            ok, reason = cuda_available()  # also makes the CUDA DLLs loadable
            if ok:
                try:
                    session = ort.InferenceSession(str(model), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
                    if "CUDAExecutionProvider" in session.get_providers():
                        return Kokoro.from_session(session, str(voices)), "cuda"
                except Exception as exc:
                    log.warning("Kokoro on GPU failed (%s); using CPU.", exc)
            elif device == "cuda":
                print(f"  ! TTS GPU unavailable ({reason}); using CPU.")
        session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
        return Kokoro.from_session(session, str(voices)), "cpu"

    def render(self, text: str) -> Audio:
        if self.multilingual and DEVANAGARI.search(text):
            # Hinglish: phonemize Hindi and English parts with their own rules, keep one voice.
            phonemes = " ".join(
                self.kokoro.tokenizer.phonemize(run, lang="hi" if DEVANAGARI.search(run) else "en-us")
                for run in _SCRIPT_RUNS.findall(text) if run.strip(" ,.!?")
            )
            return self.kokoro.create(phonemes, voice=self.voice, speed=self.speed, is_phonemes=True)
        return self.kokoro.create(text, voice=self.voice, speed=self.speed, lang="en-us")


class SystemEngine:
    """pyttsx3 renders to a WAV file (so it can be interrupted like Kokoro). Built lazily on the synth thread."""

    def __init__(self, cfg: Config):
        self.rate_scale = cfg.TTS_SPEED
        self._engine = None

    def render(self, text: str) -> Audio:
        if self._engine is None:
            import sys

            import pyttsx3

            if sys.platform == "win32":
                import comtypes
                comtypes.CoInitialize()  # SAPI is COM; this runs on a background thread
            self._engine = pyttsx3.init()
            self._engine.setProperty("rate", int(self._engine.getProperty("rate") * self.rate_scale))
            for v in self._engine.getProperty("voices"):  # prefer a female voice, like FRIDAY
                if any(n in v.name.lower() for n in ("zira", "hazel", "heera", "female", "susan")):
                    self._engine.setProperty("voice", v.id)
                    break
        fd, path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        try:
            self._engine.save_to_file(text, path)
            self._engine.runAndWait()
            with wave.open(path, "rb") as w:
                raw = w.readframes(w.getnframes())
                rate, channels, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
        finally:
            os.remove(path)
        dtype = {1: np.uint8, 2: np.int16, 4: np.int32}[width]
        samples = np.frombuffer(raw, dtype=dtype).astype(np.float32)
        samples = (samples - 128) / 128 if width == 1 else samples / float(np.iinfo(dtype).max)
        if channels > 1:
            samples = samples.reshape(-1, channels).mean(axis=1)
        return samples, rate


class SilentEngine:
    def render(self, text: str) -> Audio | None:
        return None


def chime() -> Audio:
    """A short two-tone 'attention' sound for reminders."""
    sr = 24_000
    def tone(freq, dur):
        t = np.linspace(0, dur, int(sr * dur), endpoint=False)
        env = np.minimum(1, np.minimum(t / 0.01, (dur - t) / 0.06))
        return 0.25 * np.sin(2 * np.pi * freq * t) * env
    return np.concatenate([tone(880, 0.16), np.zeros(int(sr * 0.04)), tone(1320, 0.22)]).astype(np.float32), sr


# --- Speech cleanup -----------------------------------------------------------------

_MARKDOWN_RE = re.compile(r"[*_#`>\[\]|]|https?://\S+")
_BULLET_RE = re.compile(r"(?m)^\s*(?:[-•*]|\d{1,2}[.)])\s+")
_LONE_NUMBER_RE = re.compile(r"^\s*\d{1,2}[.)]?\s*$")


def tidy(text: str) -> str:
    """Strip markdown, bullets and list numbers (for both the transcript and speech)."""
    if _LONE_NUMBER_RE.match(text):
        return ""
    text = _BULLET_RE.sub("", text)
    text = re.sub(r"\s+", " ", _MARKDOWN_RE.sub("", text)).strip(" :")
    # The model sometimes wraps a whole reply in quotes; a quote mark left alone at either end is noise.
    if text[:1] in '"\u201c' and text.count('"') + text.count("\u201c") + text.count("\u201d") == 1:
        text = text[1:].lstrip()
    elif text[-1:] in '"\u201d' and text.count('"') + text.count("\u201c") + text.count("\u201d") == 1:
        text = text[:-1].rstrip()
    elif len(text) > 2 and text[0] in '"\u201c' and text[-1] in '"\u201d' and text.count('"') <= 2:
        text = text[1:-1].strip()
    return text


def clean_for_speech(text: str) -> str:
    text = tidy(text)
    text = text.replace("°C", " degrees").replace("°F", " degrees Fahrenheit").replace("°", " degrees")
    return text.replace("%", " percent")


# --- Speaker --------------------------------------------------------------------------

class Speaker:
    """say() queues a sentence; wait() blocks until all speech is done; stop() cuts it off."""

    def __init__(self, cfg: Config, on_audio: Callable[[list[float], float], None] | None = None):
        name = cfg.TTS_ENGINE.lower()
        if name == "kokoro":
            try:
                self.engine = KokoroEngine(cfg)
            except Exception as exc:
                log.warning("Kokoro TTS unavailable (%s). Falling back to the system voice.", exc)
                print(f"  ! Kokoro TTS unavailable ({exc}); using the system voice instead.")
                self.engine = SystemEngine(cfg)
        elif name == "system":
            self.engine = SystemEngine(cfg)
        else:
            self.engine = SilentEngine()

        self.on_audio = on_audio            # HUD: loudness envelope of each clip
        self.recent: deque[str] = deque(maxlen=3)  # recently spoken text (echo filtering)
        self.last_active = 0.0
        self._gen = 0
        self._pending = 0
        self._cond = threading.Condition()
        self._texts: queue.Queue = queue.Queue()
        self._audio: queue.Queue = queue.Queue()
        threading.Thread(target=self._synth_loop, daemon=True, name="friday-tts-synth").start()
        threading.Thread(target=self._play_loop, daemon=True, name="friday-tts-play").start()

    # --- public API -----------------------------------------------------------------

    @property
    def busy(self) -> bool:
        with self._cond:
            return self._pending > 0

    def recently_active(self, seconds: float = 0.4) -> bool:
        return self.busy or (time.time() - self.last_active) < seconds

    def say(self, text: str) -> None:
        text = clean_for_speech(text)
        if not text:
            return
        with self._cond:
            self._pending += 1
            self.recent.append(text)
            self._texts.put((self._gen, text))

    def chime(self) -> None:
        with self._cond:
            self._pending += 1
            self._audio.put((self._gen, chime()))

    def stop(self) -> None:
        import sounddevice as sd

        with self._cond:
            self._gen += 1
            for q in (self._texts, self._audio):
                while True:
                    try:
                        q.get_nowait()
                    except queue.Empty:
                        break
                    self._pending -= 1
            self._cond.notify_all()
        sd.stop()

    def wait(self, timeout: float | None = None) -> bool:
        with self._cond:
            return self._cond.wait_for(lambda: self._pending <= 0, timeout)

    def spoken_text(self) -> str:
        return " ".join(self.recent)

    # --- worker threads ---------------------------------------------------------------

    def _done_one(self) -> None:
        with self._cond:
            self._pending = max(0, self._pending - 1)
            self.last_active = time.time()
            self._cond.notify_all()

    def _synth_loop(self) -> None:
        while True:
            gen, text = self._texts.get()
            audio = None
            if gen == self._gen:
                try:
                    audio = self.engine.render(text)
                except Exception as exc:
                    log.error("TTS failed: %s", exc)
            with self._cond:
                if gen == self._gen and audio is not None:
                    self._audio.put((gen, audio))
                    continue
            self._done_one()  # nothing to play: silent engine, error, or interrupted mid-synthesis

    def _play_loop(self) -> None:
        import sounddevice as sd

        while True:
            gen, (samples, sr) = self._audio.get()
            try:
                if gen == self._gen:
                    if self.on_audio:
                        hop = max(1, sr // 20)
                        env = [float(np.sqrt(np.mean(samples[i:i + hop] ** 2))) for i in range(0, len(samples), hop)]
                        self.on_audio(env, 20.0)
                    self.last_active = time.time()
                    sd.play(samples, sr)
                    sd.wait()
            except Exception as exc:
                log.error("Audio playback failed: %s", exc)
            finally:
                self._done_one()
