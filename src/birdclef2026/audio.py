from __future__ import annotations

from pathlib import Path

import numpy as np


def load_audio_mono(path: str | Path, sr: int) -> np.ndarray:
    import librosa

    y, _sr = librosa.load(str(path), sr=sr, mono=True)
    if _sr != sr:
        raise ValueError(f"Unexpected sample rate after load: {_sr} != {sr}")
    return y.astype(np.float32, copy=False)


def slice_or_pad(y: np.ndarray, start: int, length: int) -> np.ndarray:
    """
    start: sample offset
    length: number of samples to return
    """
    if start < 0:
        raise ValueError("start must be >= 0")
    end = start + length
    if start >= y.shape[0]:
        return np.zeros((length,), dtype=np.float32)
    out = y[start:end]
    if out.shape[0] < length:
        pad = np.zeros((length - out.shape[0],), dtype=np.float32)
        out = np.concatenate([out, pad], axis=0)
    return out.astype(np.float32, copy=False)

