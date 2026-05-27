from __future__ import annotations

import argparse
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .audio import load_audio_mono, slice_or_pad
from .perch_tflite import PerchTFLite
from .soundscape_labels import build_multihot, load_soundscape_labels


@dataclass(frozen=True)
class PerchLgbmArtifact:
    label_columns: list[str]
    used_label_indices: list[int]
    fallback_probas: list[float]
    model: object


def _load_label_columns(sample_submission_csv: Path) -> list[str]:
    df = pd.read_csv(sample_submission_csv, nrows=1)
    return [c for c in df.columns if c != "row_id"]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, required=True, help="Path to birdclef-2026 folder")
    p.add_argument("--perch-model-dir", type=Path, required=True, help="Folder (or .tflite) for Perch model")
    p.add_argument("--out", type=Path, default=Path("artifacts/perch_lgbm.pkl"))
    p.add_argument(
        "--include-clips",
        action="store_true",
        help="Include train_audio clips to increase label coverage (recommended for final run).",
    )
    p.add_argument(
        "--clips-per-class",
        type=int,
        default=40,
        help="Max number of clips to sample per class when --include-clips is set.",
    )
    p.add_argument("--num-leaves", type=int, default=63)
    p.add_argument("--n-estimators", type=int, default=160)
    p.add_argument("--learning-rate", type=float, default=0.05)
    p.add_argument("--max-depth", type=int, default=-1)
    args = p.parse_args(argv)

    data_dir: Path = args.data_dir
    sample_sub = data_dir / "sample_submission.csv"
    labels_csv = data_dir / "train_soundscapes_labels.csv"
    soundscape_dir = data_dir / "train_soundscapes"

    label_columns = _load_label_columns(sample_sub)
    rows = load_soundscape_labels(labels_csv)
    y = build_multihot(rows, label_columns)

    perch = PerchTFLite.from_dir(args.perch_model_dir, sample_rate=32000, window_seconds=5)
    win_len = perch.sample_rate * perch.window_seconds

    # Extract Perch embeddings for each labeled window.
    # We group by filename to avoid re-loading the same audio many times.
    x_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []
    by_file: dict[str, list[tuple[int, int, np.ndarray]]] = {}
    for i, row in enumerate(rows):
        by_file.setdefault(row.filename, []).append((row.start_seconds, row.end_seconds, y[i]))

    for fname, items in by_file.items():
        wav_path = soundscape_dir / fname
        y_audio = load_audio_mono(wav_path, sr=perch.sample_rate)

        windows: list[np.ndarray] = []
        ys: list[np.ndarray] = []
        for start_s, _end_s, yy in items:
            start_sample = int(start_s * perch.sample_rate)
            w = slice_or_pad(y_audio, start=start_sample, length=win_len)
            windows.append(w)
            ys.append(yy)

        emb = perch.embed_windows(np.stack(windows, axis=0))
        x_list.append(emb)
        y_list.append(np.stack(ys, axis=0))

    x = np.concatenate(x_list, axis=0)
    y = np.concatenate(y_list, axis=0)

    if args.include_clips:
        # Add clip audio positives to increase coverage for labels missing from soundscapes.
        # We treat each clip as a 5s window from the start (or padded), labeled by primary_label.
        train_csv = pd.read_csv(data_dir / "train.csv", usecols=["primary_label", "filename"])
        label_to_files: dict[str, list[str]] = {}
        for r in train_csv.itertuples(index=False):
            label_to_files.setdefault(str(r.primary_label), []).append(str(r.filename))

        rng = np.random.default_rng(0)
        clip_x_list: list[np.ndarray] = []
        clip_y_list: list[np.ndarray] = []
        audio_root = data_dir / "train_audio"

        label_index = {c: i for i, c in enumerate(label_columns)}
        for lab, files in label_to_files.items():
            j = label_index.get(lab)
            if j is None:
                continue
            if not files:
                continue
            take = min(int(args.clips_per_class), len(files))
            chosen = rng.choice(np.array(files, dtype=object), size=take, replace=False)
            for rel in chosen:
                wav_path = audio_root / rel
                y_audio = load_audio_mono(wav_path, sr=perch.sample_rate)
                w = slice_or_pad(y_audio, start=0, length=win_len)
                emb = perch.embed_windows(np.stack([w], axis=0))[0]
                yy = np.zeros((len(label_columns),), dtype=np.float32)
                yy[j] = 1.0
                clip_x_list.append(emb)
                clip_y_list.append(yy)

        if clip_x_list:
            x = np.concatenate([x, np.stack(clip_x_list, axis=0)], axis=0)
            y = np.concatenate([y, np.stack(clip_y_list, axis=0)], axis=0)

    # Many labels may be absent from a small training slice. Train only labels
    # with both positive and negative examples, then fill the rest by prevalence.
    n_rows = y.shape[0]
    pos = y.sum(axis=0)
    used = (pos > 0) & (pos < n_rows)
    used_indices = np.where(used)[0].astype(int).tolist()
    fallback_probas = (pos / max(n_rows, 1)).astype(np.float32).tolist()
    y_used = y[:, used_indices] if used_indices else y[:, :0]

    from lightgbm import LGBMClassifier
    from sklearn.multiclass import OneVsRestClassifier

    base = LGBMClassifier(
        n_estimators=int(args.n_estimators),
        learning_rate=float(args.learning_rate),
        num_leaves=int(args.num_leaves),
        max_depth=int(args.max_depth),
        subsample=0.9,
        colsample_bytree=0.9,
        n_jobs=1,
        verbose=-1,
    )
    clf = OneVsRestClassifier(base, n_jobs=-1)
    if y_used.shape[1] == 0:
        raise ValueError(
            "No labels have positives in train_soundscapes_labels.csv; "
            "cannot train. Check dataset path."
        )
    clf.fit(x, y_used)

    artifact = {
        "label_columns": label_columns,
        "used_label_indices": used_indices,
        "fallback_probas": fallback_probas,
        "model": clf,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("wb") as f:
        pickle.dump(artifact, f)

    print(f"Saved: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
