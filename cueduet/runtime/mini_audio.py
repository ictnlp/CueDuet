from __future__ import annotations
import math
from typing import Any
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

DEFAULT_SYSTEM_PROMPT: str | None = None
AUDIO_MARKER = "<audio>./</audio>"


class MiniCPMOSFTCollator:
    """Native MiniCPM audio prompt with assistant-text-only supervision."""

    def __init__(
        self,
        processor: Any,
        *,
        cutoff_len: int = 2048,
        system_prompt: str | None = DEFAULT_SYSTEM_PROMPT,
        sampling_rate: int = 16000,
    ) -> None:
        self.processor = processor
        self.cutoff_len = int(cutoff_len)
        self.system_prompt = None if system_prompt is None else str(system_prompt)
        self.sampling_rate = int(sampling_rate)
        self.processor.tokenizer.padding_side = "right"

    def _load_audio(self, path: str) -> np.ndarray:
        (waveform, sample_rate) = sf.read(path, dtype="float32", always_2d=True)
        if waveform.shape[0] == 0:
            raise ValueError(f"empty waveform: {path}")
        waveform = waveform.mean(axis=1, dtype=np.float32)
        if int(sample_rate) != self.sampling_rate:
            divisor = math.gcd(int(sample_rate), self.sampling_rate)
            waveform = resample_poly(
                waveform, self.sampling_rate // divisor, int(sample_rate) // divisor
            ).astype(np.float32, copy=False)
        if not np.isfinite(waveform).all():
            raise ValueError(f"non-finite waveform: {path}")
        return np.asarray(waveform, dtype=np.float32)
