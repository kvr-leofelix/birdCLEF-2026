from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def hms_to_seconds(value: str) -> int:
    hh, mm, ss = str(value).split(":")
    return int(hh) * 3600 + int(mm) * 60 + int(ss)


def row_id_to_audio_window(row_id: str) -> tuple[str, int]:
    stem, end_second = str(row_id).rsplit("_", 1)
    return f"{stem}.ogg", int(end_second)


def load_audio(path: Path, sr: int) -> np.ndarray:
    import librosa

    y, _ = librosa.load(str(path), sr=sr, mono=True)
    return y.astype(np.float32, copy=False)


def slice_or_pad(y: np.ndarray, start_sample: int, length: int) -> np.ndarray:
    end_sample = start_sample + length
    if start_sample >= len(y):
        return np.zeros(length, dtype=np.float32)
    out = y[start_sample:end_sample]
    if len(out) < length:
        out = np.pad(out, (0, length - len(out)))
    return out.astype(np.float32, copy=False)


def extract_features(window: np.ndarray, sr: int, n_mels: int) -> np.ndarray:
    import librosa

    mel = librosa.feature.melspectrogram(
        y=window,
        sr=sr,
        n_fft=2048,
        hop_length=640,
        n_mels=n_mels,
        fmin=40,
        fmax=15000,
        power=2.0,
    )
    logmel = librosa.power_to_db(mel, ref=np.max)
    delta = librosa.feature.delta(logmel)

    parts = [
        logmel.mean(axis=1),
        logmel.std(axis=1),
        logmel.max(axis=1),
        logmel.min(axis=1),
        delta.mean(axis=1),
        delta.std(axis=1),
        np.array(
            [
                float(np.mean(window)),
                float(np.std(window)),
                float(np.sqrt(np.mean(np.square(window)) + 1e-12)),
                float(np.max(np.abs(window))),
                float(librosa.feature.zero_crossing_rate(window).mean()),
                float(librosa.feature.spectral_centroid(y=window, sr=sr).mean()),
                float(librosa.feature.spectral_bandwidth(y=window, sr=sr).mean()),
                float(librosa.feature.spectral_rolloff(y=window, sr=sr, roll_percent=0.85).mean()),
            ],
            dtype=np.float32,
        ),
    ]
    return np.concatenate(parts).astype(np.float32, copy=False)


def build_multihot(label_strings: pd.Series, classes: list[str]) -> np.ndarray:
    class_index = {c: i for i, c in enumerate(classes)}
    y = np.zeros((len(label_strings), len(classes)), dtype=np.float32)
    for row_idx, labels in enumerate(label_strings.astype(str)):
        for label in labels.split(";"):
            col_idx = class_index.get(label.strip())
            if col_idx is not None:
                y[row_idx, col_idx] = 1.0
    return y


def train_features(data_dir: Path, classes: list[str], sr: int, seconds: int, n_mels: int) -> tuple[np.ndarray, np.ndarray]:
    labels = pd.read_csv(data_dir / "train_soundscapes_labels.csv")
    labels["start_seconds"] = labels["start"].map(hms_to_seconds)
    y = build_multihot(labels["primary_label"], classes)

    win_len = sr * seconds
    x_parts: list[np.ndarray] = []
    by_file = labels.groupby("filename", sort=False)

    for filename, group in by_file:
        audio = load_audio(data_dir / "train_soundscapes" / filename, sr=sr)
        for row in group.itertuples(index=False):
            start_sample = int(row.start_seconds * sr)
            window = slice_or_pad(audio, start_sample, win_len)
            x_parts.append(extract_features(window, sr=sr, n_mels=n_mels))

    return np.stack(x_parts, axis=0), y


def fit_model(x: np.ndarray, y: np.ndarray):
    from lightgbm import LGBMClassifier
    from sklearn.multiclass import OneVsRestClassifier

    n_rows = y.shape[0]
    positives = y.sum(axis=0)
    used = (positives > 0) & (positives < n_rows)
    used_indices = np.where(used)[0].astype(int).tolist()
    fallback = ((positives + 1.0) / (n_rows + 2.0)).astype(np.float32)

    if not used_indices:
        raise ValueError("No trainable labels found in train_soundscapes_labels.csv")

    base = LGBMClassifier(
        n_estimators=80,
        learning_rate=0.06,
        num_leaves=31,
        subsample=0.9,
        colsample_bytree=0.9,
        min_child_samples=10,
        n_jobs=2,
        verbose=-1,
    )
    model = OneVsRestClassifier(base, n_jobs=1)
    model.fit(x, y[:, used_indices])
    return model, used_indices, fallback


def predict_submission(
    data_dir: Path,
    sample: pd.DataFrame,
    classes: list[str],
    model,
    used_indices: list[int],
    fallback: np.ndarray,
    sr: int,
    seconds: int,
    n_mels: int,
) -> pd.DataFrame:
    win_len = sr * seconds
    used_to_model_idx = {label_idx: model_idx for model_idx, label_idx in enumerate(used_indices)}
    preds_by_row: dict[str, np.ndarray] = {}

    rows_by_file: dict[str, list[tuple[str, int]]] = {}
    for row_id in sample["row_id"].astype(str):
        filename, end_second = row_id_to_audio_window(row_id)
        rows_by_file.setdefault(filename, []).append((row_id, end_second))

    for filename, row_items in rows_by_file.items():
        audio_path = data_dir / "test_soundscapes" / filename
        if not audio_path.exists():
            for row_id, _ in row_items:
                preds_by_row[row_id] = fallback
            continue

        audio = load_audio(audio_path, sr=sr)
        features = []
        row_ids = []
        for row_id, end_second in row_items:
            start_second = end_second - seconds
            window = slice_or_pad(audio, int(start_second * sr), win_len)
            features.append(extract_features(window, sr=sr, n_mels=n_mels))
            row_ids.append(row_id)

        proba = model.predict_proba(np.stack(features, axis=0))
        if isinstance(proba, list):
            proba = np.stack([p[:, 1] for p in proba], axis=1)
        proba = np.asarray(proba, dtype=np.float32)

        for row_pos, row_id in enumerate(row_ids):
            full = fallback.copy()
            for label_idx, model_idx in used_to_model_idx.items():
                full[label_idx] = proba[row_pos, model_idx]
            preds_by_row[row_id] = np.clip(full, 1e-6, 1.0 - 1e-6)

    out = pd.DataFrame({"row_id": sample["row_id"].values})
    pred_matrix = np.stack([preds_by_row[str(row_id)] for row_id in sample["row_id"].values], axis=0)
    for col_idx, col in enumerate(classes):
        out[col] = pred_matrix[:, col_idx]
    return out[sample.columns]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=Path("submission.csv"))
    parser.add_argument("--sr", type=int, default=32000)
    parser.add_argument("--seconds", type=int, default=5)
    parser.add_argument("--n-mels", type=int, default=64)
    args = parser.parse_args()

    if args.data_dir is None:
        sample_path = next(Path("/kaggle/input").rglob("sample_submission.csv"))
        data_dir = sample_path.parent
    else:
        data_dir = args.data_dir
        sample_path = data_dir / "sample_submission.csv"

    sample = pd.read_csv(sample_path)
    classes = [c for c in sample.columns if c != "row_id"]

    x, y = train_features(data_dir, classes, sr=args.sr, seconds=args.seconds, n_mels=args.n_mels)
    print("Train features:", x.shape, "labels:", y.shape)

    model, used_indices, fallback = fit_model(x, y)
    print("Trainable labels:", len(used_indices))

    out = predict_submission(
        data_dir=data_dir,
        sample=sample,
        classes=classes,
        model=model,
        used_indices=used_indices,
        fallback=fallback,
        sr=args.sr,
        seconds=args.seconds,
        n_mels=args.n_mels,
    )
    out.to_csv(args.out, index=False)
    print("Wrote:", args.out)
    print("Shape:", out.shape)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

