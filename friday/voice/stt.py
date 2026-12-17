"""
Local speech-to-text with faster-whisper. The model downloads once into models/whisper.
"""

import numpy as np

from friday.config import Config


class WhisperSTT:
    def __init__(self, cfg: Config):
        from faster_whisper import WhisperModel

        self.language = cfg.WHISPER_LANGUAGE or None
        self.model = WhisperModel(
            cfg.WHISPER_MODEL,
            device=cfg.WHISPER_DEVICE,
            compute_type=cfg.WHISPER_COMPUTE_TYPE,
            download_root=str(cfg.MODELS_DIR / "whisper"),
        )

    def transcribe(self, audio: np.ndarray) -> str:
        segments, _ = self.model.transcribe(
            audio,
            language=self.language,
            beam_size=1,
            vad_filter=True,
            condition_on_previous_text=False,
        )
        # Drop segments Whisper itself thinks are not speech (avoids "Thank you." hallucinations).
        text = " ".join(s.text.strip() for s in segments if s.no_speech_prob < 0.6)
        return text.strip()
