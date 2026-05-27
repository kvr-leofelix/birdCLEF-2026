from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .audio import load_audio_mono, slice_or_pad
from .perch_tflite import PerchTFLite


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, required=True, help="Path to birdclef-2026 folder")
    p.add_argument("--perch-model-dir", type=Path, required=True, help="Folder (or .tflite) for Perch model")
    args = p.parse_args(argv)

    perch = PerchTFLite.from_dir(args.perch_model_dir, sample_rate=32000, window_seconds=5)
    win_len = perch.sample_rate * perch.window_seconds

    train_soundscapes = args.data_dir / "train_soundscapes"
    first = next(iter(sorted(train_soundscapes.glob("*.ogg"))), None)
    if first is None:
        raise FileNotFoundError(f"No .ogg files found in {train_soundscapes}")

    y = load_audio_mono(first, sr=perch.sample_rate)
    w0 = slice_or_pad(y, start=0, length=win_len)
    emb = perch.embed_windows(np.stack([w0], axis=0))
    print(f"OK: model={perch.model_path.name} file={first.name} embedding_shape={tuple(emb.shape)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

