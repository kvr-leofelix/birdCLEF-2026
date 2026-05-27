from __future__ import annotations

import argparse
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .audio import load_audio_mono, slice_or_pad
from .perch_tflite import PerchTFLite
from .timeutil import make_row_id


@dataclass(frozen=True)
class PerchLgbmArtifact:
    label_columns: list[str]
    used_label_indices: list[int]
    fallback_probas: list[float]
    model: object


def _load_artifact(path: Path) -> PerchLgbmArtifact:
    with path.open("rb") as f:
        obj = pickle.load(f)
    if isinstance(obj, dict):
        return PerchLgbmArtifact(
            label_columns=list(obj["label_columns"]),
            used_label_indices=list(obj["used_label_indices"]),
            fallback_probas=list(obj["fallback_probas"]),
            model=obj["model"],
        )
    # Duck-typing: tolerate artifact created elsewhere as long as it has these attrs.
    return PerchLgbmArtifact(
        label_columns=list(obj.label_columns),
        used_label_indices=list(getattr(obj, "used_label_indices", list(range(len(obj.label_columns))))),
        fallback_probas=list(getattr(obj, "fallback_probas", [0.0] * len(obj.label_columns))),
        model=obj.model,
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, required=True, help="Path to birdclef-2026 folder")
    p.add_argument("--perch-model-dir", type=Path, required=True, help="Folder (or .tflite) for Perch model")
    p.add_argument("--artifact", type=Path, default=Path("artifacts/perch_lgbm.pkl"))
    p.add_argument("--out", type=Path, default=Path("submission.csv"))
    p.add_argument("--soundscapes-subdir", type=str, default="test_soundscapes")
    args = p.parse_args(argv)

    data_dir: Path = args.data_dir
    soundscapes_dir = data_dir / args.soundscapes_subdir
    sample_sub_path = data_dir / "sample_submission.csv"

    artifact = _load_artifact(args.artifact)
    perch = PerchTFLite.from_dir(args.perch_model_dir, sample_rate=32000, window_seconds=5)
    win_len = perch.sample_rate * perch.window_seconds

    # Use sample_submission row_id ordering as canonical (Kaggle-safe).
    sample = pd.read_csv(sample_sub_path, usecols=["row_id"])

    # row_id format: "<filename_stem>_<end_seconds>"
    # We infer filename and start/end seconds from this.
    file_to_ends: dict[str, list[int]] = {}
    for rid in sample["row_id"].tolist():
        stem, end_s = rid.rsplit("_", 1)
        file_to_ends.setdefault(stem, []).append(int(end_s))

    preds_by_row: dict[str, np.ndarray] = {}
    fallback = np.asarray(artifact.fallback_probas, dtype=np.float32)
    if fallback.shape[0] != len(artifact.label_columns):
        fallback = np.zeros((len(artifact.label_columns),), dtype=np.float32)

    for stem, ends in file_to_ends.items():
        wav_path = soundscapes_dir / f"{stem}.ogg"
        if not wav_path.exists():
            for end_s in ends:
                preds_by_row[make_row_id(f"{stem}.ogg", end_s)] = fallback
            continue

        y_audio = load_audio_mono(wav_path, sr=perch.sample_rate)

        # Ends are usually 5,10,...,60. We'll process in sorted order.
        ends_sorted = sorted(ends)
        windows: list[np.ndarray] = []
        row_ids: list[str] = []
        for end_s in ends_sorted:
            start_s = end_s - perch.window_seconds
            start_sample = int(start_s * perch.sample_rate)
            w = slice_or_pad(y_audio, start=start_sample, length=win_len)
            windows.append(w)
            row_ids.append(make_row_id(f"{stem}.ogg", end_s))

        emb = perch.embed_windows(np.stack(windows, axis=0))
        proba = artifact.model.predict_proba(emb)

        # OneVsRestClassifier.predict_proba returns list per class in some sklearn versions.
        if isinstance(proba, list):
            proba = np.stack([p[:, 1] for p in proba], axis=1)
        else:
            proba = np.asarray(proba)

        for rid, pvec in zip(row_ids, proba, strict=True):
            preds_by_row[rid] = pvec.astype(np.float32, copy=False)

    out = pd.DataFrame({"row_id": sample["row_id"]})
    used = artifact.used_label_indices
    used_to_model_index = {j: k for k, j in enumerate(used)}
    for j, col in enumerate(artifact.label_columns):
        k = used_to_model_index.get(j)
        if k is not None:
            out[col] = [float(preds_by_row[rid][k]) for rid in sample["row_id"]]
        else:
            out[col] = float(fallback[j]) if j < fallback.shape[0] else 0.0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"Wrote: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
