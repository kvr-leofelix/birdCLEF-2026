from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from birdclef2026.audio import load_audio_mono, slice_or_pad


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, required=True)
    args = p.parse_args()

    sd = args.data_dir / "train_soundscapes"
    first = next(iter(sorted(sd.glob("*.ogg"))), None)
    if first is None:
        raise FileNotFoundError(f"No .ogg in {sd}")

    y = load_audio_mono(first, sr=32000)
    w = slice_or_pad(y, start=0, length=32000 * 5)
    print(f"OK: {first.name} audio_len={y.shape[0]} window_mean={float(np.mean(w)):.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
