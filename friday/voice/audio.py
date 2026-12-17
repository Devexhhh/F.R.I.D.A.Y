"""
Microphone capture with a simple energy-based voice activity detector.

Flow: calibrate the room's noise floor once, then for each turn wait for speech,
record until you pause for SILENCE_SECONDS, and hand back 16 kHz mono float32 audio.
"""

from collections import deque

import numpy as np
import sounddevice as sd

SAMPLE_RATE = 16_000
FRAME_MS = 30
FRAME = SAMPLE_RATE * FRAME_MS // 1000
PRE_ROLL_FRAMES = 10      # ~300 ms kept from before speech started
START_FRAMES = 3          # ~90 ms of loud frames needed to count as speech
MIN_SPEECH_FRAMES = 8     # ignore blips shorter than ~240 ms


def _device(value: str):
    if not value:
        return None
    return int(value) if value.isdigit() else value


def _rms(block: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(block), dtype=np.float64)))


class Microphone:
    def __init__(self, device: str = "", threshold: float = 0.0,
                 silence_seconds: float = 0.8, max_seconds: float = 30.0):
        self.device = _device(device)
        self.threshold = threshold
        self.silence_frames = max(1, int(silence_seconds * 1000 / FRAME_MS))
        self.max_frames = int(max_seconds * 1000 / FRAME_MS)

    def _stream(self) -> sd.InputStream:
        return sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                              blocksize=FRAME, device=self.device)

    def calibrate(self, seconds: float = 1.0) -> float:
        """Measure background noise and set the speech threshold above it."""
        if self.threshold > 0:
            return self.threshold
        levels = []
        with self._stream() as stream:
            for _ in range(int(seconds * 1000 / FRAME_MS)):
                block, _ = stream.read(FRAME)
                levels.append(_rms(block))
        noise = float(np.percentile(levels, 90)) if levels else 0.0
        self.threshold = max(noise * 3.0, 0.008)
        return self.threshold

    def listen(self) -> np.ndarray | None:
        """Block until one utterance is captured. Returns None if it was just a blip."""
        pre_roll: deque[np.ndarray] = deque(maxlen=PRE_ROLL_FRAMES)
        frames: list[np.ndarray] = []
        loud_run = silent_run = speech_frames = 0
        speaking = False

        with self._stream() as stream:
            while True:
                block, _ = stream.read(FRAME)
                block = block[:, 0].copy()
                loud = _rms(block) > self.threshold

                if not speaking:
                    pre_roll.append(block)
                    loud_run = loud_run + 1 if loud else 0
                    if loud_run >= START_FRAMES:
                        speaking = True
                        frames.extend(pre_roll)
                        speech_frames = loud_run
                    continue

                frames.append(block)
                if loud:
                    speech_frames += 1
                    silent_run = 0
                else:
                    silent_run += 1
                if silent_run >= self.silence_frames or len(frames) >= self.max_frames:
                    break

        if speech_frames < MIN_SPEECH_FRAMES:
            return None
        return np.concatenate(frames)
