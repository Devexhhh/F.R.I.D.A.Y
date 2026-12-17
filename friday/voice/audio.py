"""
Microphone capture with a simple energy-based voice activity detector.

The mic stream runs continuously (callback -> queue), so nothing is lost while
Whisper is transcribing. listen() pulls frames and returns one utterance.

Two modes:
  normal   — FRIDAY is quiet: any speech above the threshold counts.
  barge-in — FRIDAY is talking: the threshold is raised (her own voice leaks
             into the mic) and utterances are capped at a few seconds.
"""

import queue
import time
from collections import deque
from typing import Callable

import numpy as np
import sounddevice as sd

SAMPLE_RATE = 16_000
FRAME_MS = 30
FRAME = SAMPLE_RATE * FRAME_MS // 1000
PRE_ROLL_FRAMES = 10      # ~300 ms kept from before speech started
START_FRAMES = 3          # ~90 ms of loud frames needed to count as speech
MIN_SPEECH_FRAMES = 8     # ignore blips shorter than ~240 ms
BARGE_MAX_SECONDS = 4.0


def _device(value: str):
    if not value:
        return None
    return int(value) if value.isdigit() else value


def _rms(block: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(block), dtype=np.float64)))


class Microphone:
    def __init__(self, device: str = "", threshold: float = 0.0, silence_seconds: float = 0.8,
                 max_seconds: float = 30.0, barge_multiplier: float = 2.5):
        self.device = _device(device)
        self.threshold = threshold
        self.barge_multiplier = barge_multiplier
        self.silence_frames = max(1, int(silence_seconds * 1000 / FRAME_MS))
        self.max_frames = int(max_seconds * 1000 / FRAME_MS)
        self._frames: queue.Queue[np.ndarray] = queue.Queue()
        self._stream: sd.InputStream | None = None

    # --- stream ---------------------------------------------------------------

    def start(self) -> None:
        def callback(indata, frames, time_info, status):
            self._frames.put(indata[:, 0].copy())

        self._stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                                      blocksize=FRAME, device=self.device, callback=callback)
        self._stream.start()

    def close(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def _read(self, timeout: float = 0.5) -> np.ndarray | None:
        try:
            return self._frames.get(timeout=timeout)
        except queue.Empty:
            return None

    def flush(self) -> None:
        while not self._frames.empty():
            try:
                self._frames.get_nowait()
            except queue.Empty:
                break

    # --- calibration & capture ----------------------------------------------------

    def calibrate(self, seconds: float = 1.0) -> float:
        """Measure background noise and set the speech threshold above it."""
        if self.threshold > 0:
            return self.threshold
        levels = []
        deadline = time.time() + seconds + 2
        while len(levels) < int(seconds * 1000 / FRAME_MS) and time.time() < deadline:
            block = self._read()
            if block is not None:
                levels.append(_rms(block))
        noise = float(np.percentile(levels, 90)) if levels else 0.0
        self.threshold = max(noise * 3.0, 0.008)
        return self.threshold

    def listen(self, is_speaking: Callable[[], bool] = lambda: False,
               on_level: Callable[[float], None] | None = None,
               should_stop: Callable[[], bool] = lambda: False) -> tuple[np.ndarray | None, bool]:
        """Capture one utterance. Returns (audio or None, captured_while_friday_spoke)."""
        barge = is_speaking()
        threshold = self.threshold * (self.barge_multiplier if barge else 1.0)
        max_frames = int(BARGE_MAX_SECONDS * 1000 / FRAME_MS) if barge else self.max_frames

        pre_roll: deque[np.ndarray] = deque(maxlen=PRE_ROLL_FRAMES)
        frames: list[np.ndarray] = []
        loud_run = silent_run = speech_frames = 0
        speaking = False
        last_level = 0.0

        while not should_stop():
            block = self._read()
            if block is None:
                continue
            level = _rms(block)
            if on_level and time.time() - last_level > 0.08:
                on_level(level)
                last_level = time.time()
            loud = level > threshold

            if not speaking:
                if is_speaking() != barge:
                    return None, barge  # FRIDAY started/stopped talking: restart in the right mode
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
            if silent_run >= self.silence_frames or len(frames) >= max_frames:
                break

        if speech_frames < MIN_SPEECH_FRAMES:
            return None, barge
        return np.concatenate(frames), barge
