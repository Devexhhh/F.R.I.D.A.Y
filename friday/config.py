"""
Configuration — every setting comes from environment variables (or .env),
with defaults that work out of the box on a local machine. No API keys needed.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _env(name: str, default: str) -> str:
    value = os.getenv(name, "").strip()
    return value or default


def _env_float(name: str, default: float) -> float:
    try:
        return float(_env(name, str(default)))
    except ValueError:
        return default


class Config:
    # --- Identity -----------------------------------------------------------
    SERVER_NAME: str = _env("SERVER_NAME", "Friday")
    USER_TITLE: str = _env("USER_TITLE", "boss")  # how FRIDAY addresses you
    DEBUG: bool = _env("DEBUG", "false").lower() == "true"

    # --- LLM (Ollama) -------------------------------------------------------
    OLLAMA_HOST: str = _env("OLLAMA_HOST", "http://127.0.0.1:11434")
    OLLAMA_MODEL: str = _env("OLLAMA_MODEL", "llama3.1")
    OLLAMA_KEEP_ALIVE: str = _env("OLLAMA_KEEP_ALIVE", "30m")
    OLLAMA_TEMPERATURE: float = _env_float("OLLAMA_TEMPERATURE", 0.6)

    # --- Speech-to-text (faster-whisper) ------------------------------------
    WHISPER_MODEL: str = _env("WHISPER_MODEL", "base.en")      # tiny.en | base.en | small.en | medium.en | large-v3
    WHISPER_DEVICE: str = _env("WHISPER_DEVICE", "cpu")        # cpu | cuda
    WHISPER_COMPUTE_TYPE: str = _env("WHISPER_COMPUTE_TYPE", "int8")  # int8 (cpu) | float16 (cuda)
    WHISPER_LANGUAGE: str = _env("WHISPER_LANGUAGE", "en")

    # --- Text-to-speech -----------------------------------------------------
    TTS_ENGINE: str = _env("TTS_ENGINE", "kokoro")             # kokoro | system | none
    KOKORO_MODEL: str = _env("KOKORO_MODEL", "kokoro-v1.0.int8.onnx")  # or kokoro-v1.0.onnx (bigger, slightly better)
    KOKORO_VOICE: str = _env("KOKORO_VOICE", "af_heart")       # af_heart, af_bella, af_nicole, bf_emma, ...
    KOKORO_LANG: str = _env("KOKORO_LANG", "en-us")
    TTS_SPEED: float = _env_float("TTS_SPEED", 1.1)

    # --- Microphone ---------------------------------------------------------
    MIC_DEVICE: str = _env("MIC_DEVICE", "")                   # blank = system default; or index / name
    MIC_THRESHOLD: float = _env_float("MIC_THRESHOLD", 0.0)    # 0 = auto-calibrate from room noise
    SILENCE_SECONDS: float = _env_float("SILENCE_SECONDS", 0.8)  # pause length that ends your turn
    MAX_UTTERANCE_SECONDS: float = _env_float("MAX_UTTERANCE_SECONDS", 30.0)

    # --- Paths --------------------------------------------------------------
    MODELS_DIR: Path = Path(_env("MODELS_DIR", str(PROJECT_ROOT / "models")))


config = Config()
