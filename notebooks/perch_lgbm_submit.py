"""
Kaggle-ready script (can be pasted into a Kaggle Notebook cell) to:
1) Locate Perch TFLite model under /kaggle/input
2) Train a Perch-embedding + LightGBM (One-vs-Rest) classifier
3) Write submission.csv

Usage (Kaggle):
!pip -q install -r /kaggle/input/<your-uploaded-repo-or-dataset>/requirements-kaggle.txt
!python /kaggle/input/<your-uploaded-repo-or-dataset>/notebooks/perch_lgbm_submit.py --data-dir /kaggle/input/birdclef-2026
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def find_first_model_file(root: Path) -> Path:
    for p in root.rglob("*.tflite"):
        if p.is_file():
            return p
    for p in root.rglob("saved_model.pb"):
        if p.is_file():
            return p
    raise FileNotFoundError(f"No .tflite or saved_model.pb found under: {root}")


def autodetect_perch_dir() -> Path:
    # Kaggle usually mounts models under /kaggle/input/<name>/...
    base = Path("/kaggle/input")
    if not base.exists():
        raise FileNotFoundError("Expected /kaggle/input to exist (are you running on Kaggle?)")

    # Prefer known keywords.
    candidates: list[Path] = []
    for d in base.iterdir():
        if not d.is_dir():
            continue
        name = d.name.lower()
        if "perch" in name or "bird-vocalization" in name or "vocalization" in name:
            candidates.append(d)

    # Fallback: search all inputs for any tflite
    search_roots = candidates or [d for d in base.iterdir() if d.is_dir()]
    search_roots = sorted(
        search_roots,
        key=lambda p: (
            "v2" not in p.name.lower(),
            "perch" not in p.name.lower(),
            p.name.lower(),
        ),
    )
    best = None
    for r in search_roots:
        try:
            _ = find_first_model_file(r)
            best = r
            break
        except FileNotFoundError:
            continue
    if best is None:
        raise FileNotFoundError(
            "Could not find any .tflite or saved_model.pb under /kaggle/input. Add Perch model as an input."
        )
    return best


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--perch-model-dir", type=Path, default=None)
    p.add_argument("--artifact", type=Path, default=Path("artifacts/perch_lgbm.pkl"))
    p.add_argument("--out", type=Path, default=Path("submission.csv"))
    p.add_argument("--include-clips", action="store_true")
    p.add_argument("--clips-per-class", type=int, default=40)
    args = p.parse_args(argv)

    # Make repo importable when executed as a script.
    repo_root = Path(__file__).resolve().parents[1]
    os.environ.setdefault("PYTHONPATH", str(repo_root / "src"))
    sys.path.insert(0, str(repo_root / "src"))

    from birdclef2026.infer_perch_lgbm import main as infer_main
    from birdclef2026.train_perch_lgbm import main as train_main

    perch_dir = args.perch_model_dir or autodetect_perch_dir()
    print(f"Perch model dir: {perch_dir}")

    # Train (quick baseline: uses only expert-labeled soundscapes).
    train_main(
        (
            [
                "--data-dir",
                str(args.data_dir),
                "--perch-model-dir",
                str(perch_dir),
                "--out",
                str(args.artifact),
            ]
            + (["--include-clips", "--clips-per-class", str(args.clips_per_class)] if args.include_clips else [])
        )
    )

    # Infer on test soundscapes.
    infer_main(
        [
            "--data-dir",
            str(args.data_dir),
            "--perch-model-dir",
            str(perch_dir),
            "--artifact",
            str(args.artifact),
            "--out",
            str(args.out),
        ]
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
