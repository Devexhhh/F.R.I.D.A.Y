"""
Configuration — every setting comes from environment variables (or .env),
with defaults that work out of the box on a local machine. No API keys needed.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def _env(name: str, default: str) -> str:
    value = os.getenv(name, "").strip()
    return value or default


def _env_float(name: str, default: float) -> float:
    try:
        return float(_env(name, str(default)))
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(_env(name, str(default)))
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    return _env(name, "true" if default else "false").lower() in ("1", "true", "yes", "on")


def _env_path(name: str, default: Path) -> Path:
    path = Path(os.path.expandvars(os.path.expanduser(_env(name, str(default)))))
    return path if path.is_absolute() else PROJECT_ROOT / path  # ./data means the project's data folder


class Config:
    # --- Identity -----------------------------------------------------------
    SERVER_NAME: str = _env("SERVER_NAME", "Friday")
    USER_TITLE: str = _env("USER_TITLE", "boss")  # how FRIDAY addresses you
    HOME_CITY: str = _env("HOME_CITY", "")        # used by the morning briefing
    NEWS_OPEN_MONITOR: bool = _env_bool("NEWS_OPEN_MONITOR", True)  # open worldmonitor.app after a news brief
    DEBUG: bool = _env_bool("DEBUG", False)

    # --- Language -------------------------------------------------------------
    # en    = English only (fastest, most accurate)
    # multi = English + Hindi / Hinglish (multilingual Whisper, Hindi-capable voice)
    LANGUAGE: str = _env("FRIDAY_LANGUAGE", "en").lower()

    # --- LLM (Ollama) -------------------------------------------------------
    OLLAMA_HOST: str = _env("OLLAMA_HOST", "http://127.0.0.1:11434")
    OLLAMA_MODEL: str = _env("OLLAMA_MODEL", "llama3.1")
    OLLAMA_KEEP_ALIVE: str = _env("OLLAMA_KEEP_ALIVE", "30m")
    OLLAMA_TEMPERATURE: float = _env_float("OLLAMA_TEMPERATURE", 0.6)
    OLLAMA_NUM_CTX: int = _env_int("OLLAMA_NUM_CTX", 6144)     # conversation + routed tools; smaller = faster
    VISION_MODEL: str = _env("VISION_MODEL", "gemma3:4b")       # for "what's on my screen"
    EMBED_MODEL: str = _env("EMBED_MODEL", "nomic-embed-text")  # for memory + document search

    # --- Speech-to-text (faster-whisper) ------------------------------------
    WHISPER_MODEL: str = _env("WHISPER_MODEL", "")             # blank = base.en (en) / small (multi)
    WHISPER_DEVICE: str = _env("WHISPER_DEVICE", "auto")       # auto | cpu | cuda
    WHISPER_COMPUTE_TYPE: str = _env("WHISPER_COMPUTE_TYPE", "")  # blank = int8 on cpu, int8_float16 on cuda

    # --- Text-to-speech -----------------------------------------------------
    TTS_ENGINE: str = _env("TTS_ENGINE", "kokoro")             # kokoro | system | none
    KOKORO_MODEL: str = _env("KOKORO_MODEL", "kokoro-v1.0.int8.onnx")
    KOKORO_VOICE: str = _env("KOKORO_VOICE", "af_heart")       # English voice
    KOKORO_VOICE_HINDI: str = _env("KOKORO_VOICE_HINDI", "hf_alpha")  # used in multi mode
    TTS_SPEED: float = _env_float("TTS_SPEED", 1.1)
    TTS_DEVICE: str = _env("TTS_DEVICE", "auto")               # auto | cpu | cuda (Kokoro)

    # --- Wake word & interruption ------------------------------------------
    WAKE_WORD: bool = _env_bool("WAKE_WORD", True)             # require "Hey FRIDAY" (voice mode)
    AWAKE_SECONDS: float = _env_float("AWAKE_SECONDS", 20.0)   # follow-ups without the wake word
    BARGE_IN: bool = _env_bool("BARGE_IN", True)               # "stop" / "wait" interrupts her
    BARGE_IN_SENSITIVITY: float = _env_float("BARGE_IN_SENSITIVITY", 2.5)  # x mic threshold while she talks

    # --- Microphone ---------------------------------------------------------
    MIC_DEVICE: str = _env("MIC_DEVICE", "")                   # blank = system default; or index / name
    MIC_THRESHOLD: float = _env_float("MIC_THRESHOLD", 0.0)    # 0 = auto-calibrate from room noise
    SILENCE_SECONDS: float = _env_float("SILENCE_SECONDS", 0.8)
    MAX_UTTERANCE_SECONDS: float = _env_float("MAX_UTTERANCE_SECONDS", 30.0)

    # --- HUD dashboard ------------------------------------------------------
    HUD: bool = _env_bool("HUD", True)
    HUD_PORT: int = _env_int("HUD_PORT", 7777)
    HUD_OPEN: bool = _env_bool("HUD_OPEN", True)               # open it in the browser on start

    # --- Paths --------------------------------------------------------------
    MODELS_DIR: Path = _env_path("MODELS_DIR", PROJECT_ROOT / "models")
    DATA_DIR: Path = _env_path("DATA_DIR", PROJECT_ROOT / "data")          # memory, reminders, notes
    DOCS_DIR: Path = _env_path("DOCS_DIR", Path.home() / "Documents" / "FRIDAY")  # files to chat with
    SCREENSHOT_DIR: Path = _env_path("SCREENSHOT_DIR", Path.home() / "Pictures" / "FRIDAY")

    @property
    def multilingual(self) -> bool:
        return self.LANGUAGE in ("multi", "hi", "hinglish")


config = Config()
