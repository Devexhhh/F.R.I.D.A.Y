"""
Local speech-to-text with faster-whisper.

- GPU: WHISPER_DEVICE=auto uses your NVIDIA card when the CUDA libraries are
  present (`uv sync --extra gpu`), otherwise it quietly falls back to CPU.
- Hindi / Hinglish: in multi mode a multilingual model is used and detection is
  restricted to English vs Hindi (Whisper otherwise often writes Hindi as Urdu).
"""

import ctypes
import logging
import os
import sys
from pathlib import Path

import numpy as np

from friday.config import Config

log = logging.getLogger("friday.stt")

INDIC_LIKE = {"hi", "ur", "pa", "mr", "ne", "bn", "gu", "sa"}  # usually Hindi misdetected
_WIN_DLLS = ["cublasLt64_12.dll", "cublas64_12.dll", "cudnn64_9.dll", "cudnn_ops64_9.dll",
             "cudnn_cnn64_9.dll", "cudnn_adv64_9.dll", "cudnn_graph64_9.dll",
             "cudnn_engines_precompiled64_9.dll", "cudnn_engines_runtime_compiled64_9.dll",
             "cudnn_heuristic64_9.dll"]


def _nvidia_lib_dirs() -> list[Path]:
    try:
        import nvidia  # namespace package from nvidia-cublas-cu12 / nvidia-cudnn-cu12
    except ImportError:
        return []
    sub = "bin" if sys.platform == "win32" else "lib"
    return [d / sub for root in map(Path, nvidia.__path__) for d in root.iterdir() if (d / sub).is_dir()]


def cuda_available() -> tuple[bool, str]:
    """Check for a CUDA GPU and make cuBLAS / cuDNN loadable. Returns (ok, reason)."""
    try:
        import ctranslate2
        if ctranslate2.get_cuda_device_count() == 0:
            return False, "no CUDA GPU found"
    except Exception as exc:
        return False, f"CUDA check failed: {exc}"

    dirs = _nvidia_lib_dirs()
    if sys.platform == "win32":
        for d in dirs:
            os.add_dll_directory(str(d))
            os.environ["PATH"] = str(d) + os.pathsep + os.environ.get("PATH", "")
        for name in _WIN_DLLS:
            path = next((d / name for d in dirs if (d / name).exists()), None)
            try:
                ctypes.WinDLL(str(path) if path else name)  # preload so CTranslate2 finds them
            except OSError:
                return False, f"{name} not found — run: uv sync --extra gpu"
    else:
        for name in ("libcublas.so.12", "libcudnn_ops.so.9"):
            path = next((d / name for d in dirs if (d / name).exists()), None)
            try:
                ctypes.CDLL(str(path) if path else name, mode=ctypes.RTLD_GLOBAL)
            except OSError:
                return False, f"{name} not found — run: uv sync --extra gpu"
    return True, "ok"


class WhisperSTT:
    def __init__(self, cfg: Config):
        from faster_whisper import WhisperModel

        self.multilingual = cfg.multilingual
        device = cfg.WHISPER_DEVICE.lower()
        if device in ("auto", "cuda"):
            ok, reason = cuda_available()
            if not ok and device == "cuda":
                print(f"  ! GPU requested but unavailable ({reason}); using CPU.")
            device = "cuda" if ok else "cpu"

        model = cfg.WHISPER_MODEL
        if not model:
            if self.multilingual:
                model = "small"
            else:
                model = "small.en" if device == "cuda" else "base.en"
        if self.multilingual and model.endswith(".en"):
            print(f"  ! {model} is English-only; using 'small' for Hindi/Hinglish.")
            model = "small"
        compute = cfg.WHISPER_COMPUTE_TYPE or ("int8_float16" if device == "cuda" else "int8")

        def load(dev: str, ctype: str):
            return WhisperModel(model, device=dev, compute_type=ctype,
                                download_root=str(cfg.MODELS_DIR / "whisper"))

        try:
            self.model = load(device, compute)
            # Warm-up: actually run the encoder+decoder once so GPU problems surface now, not mid-conversation.
            noise = (np.random.default_rng(0).standard_normal(16000) * 0.01).astype(np.float32)
            list(self.model.transcribe(noise, language="en", beam_size=1, vad_filter=False)[0])
        except Exception as exc:
            if device != "cuda":
                raise
            print(f"  ! GPU Whisper failed ({exc}); using CPU.")
            device, compute = "cpu", "int8"
            self.model = load(device, compute)
        self.device, self.model_name = device, model

    def _transcribe(self, audio: np.ndarray, language: str | None):
        return self.model.transcribe(audio, language=language, beam_size=1, vad_filter=True,
                                     condition_on_previous_text=False, hotwords="Friday")

    def transcribe(self, audio: np.ndarray) -> str:
        if not self.multilingual:
            segments, _ = self._transcribe(audio, "en")
        else:
            segments, info = self._transcribe(audio, None)
            if info.language not in ("en", "hi"):
                forced = "hi" if info.language in INDIC_LIKE else "en"
                segments, _ = self._transcribe(audio, forced)
        # Drop segments Whisper itself thinks are not speech (avoids "Thank you." hallucinations).
        return " ".join(s.text.strip() for s in segments if s.no_speech_prob < 0.6).strip()
