from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd


ROW_RE = re.compile(
    r"BC2026_(?:Train|Test)_(?P<rec>\d+)_S(?P<site>\d+)_(?P<date>\d{8})_(?P<time>\d{6})(?:_(?P<end>\d+))?"
)


def parse_meta(value: str) -> tuple[str, int, int]:
    match = ROW_RE.search(str(value))
    if not match:
        return "UNK", -1, -1
    site = f"S{match.group('site')}"
    hour = int(match.group("time")[:2])
    end_second = int(match.group("end") or 0)
    return site, hour, end_second


def make_multihot(label_strings: pd.Series, classes: list[str]) -> np.ndarray:
    class_index = {c: i for i, c in enumerate(classes)}
    y = np.zeros((len(label_strings), len(classes)), dtype=np.float32)
    for row_idx, labels in enumerate(label_strings.astype(str)):
        for label in labels.split(";"):
            col_idx = class_index.get(label.strip())
            if col_idx is not None:
                y[row_idx, col_idx] = 1.0
    return y


def smoothed_table(keys: pd.Series, y: np.ndarray, base: np.ndarray, alpha: float) -> dict[str, np.ndarray]:
    table: dict[str, np.ndarray] = {}
    counts: dict[str, int] = {}
    for idx, key in enumerate(keys.astype(str)):
        if key not in table:
            table[key] = np.zeros(y.shape[1], dtype=np.float32)
            counts[key] = 0
        table[key] += y[idx]
        counts[key] += 1
    return {key: (value + alpha * base) / (counts[key] + alpha) for key, value in table.items()}


def main() -> int:
    root = Path("/kaggle/input")
    if not root.exists():
        root = Path("birdclef-2026")
    sample_path = next(root.rglob("sample_submission.csv"))
    data_dir = sample_path.parent

    sample = pd.read_csv(sample_path)
    classes = [c for c in sample.columns if c != "row_id"]

    labels = pd.read_csv(data_dir / "train_soundscapes_labels.csv")
    labels[["site", "hour", "end_second"]] = labels["filename"].apply(lambda x: pd.Series(parse_meta(x)))
    labels["site_hour"] = labels["site"].astype(str) + "|" + labels["hour"].astype(str)

    y = make_multihot(labels["primary_label"], classes)
    base = (y.sum(axis=0) + 1.0) / (len(labels) + 2.0)

    by_site = smoothed_table(labels["site"], y, base, alpha=12.0)
    by_hour = smoothed_table(labels["hour"], y, base, alpha=24.0)
    by_site_hour = smoothed_table(labels["site_hour"], y, base, alpha=32.0)

    row_meta = sample["row_id"].apply(lambda x: pd.Series(parse_meta(x)))
    row_meta.columns = ["site", "hour", "end_second"]
    row_meta["site_hour"] = row_meta["site"].astype(str) + "|" + row_meta["hour"].astype(str)

    preds = np.zeros((len(sample), len(classes)), dtype=np.float32)
    for idx, row in row_meta.iterrows():
        pred = 0.60 * base.copy()
        pred += 0.20 * by_site.get(str(row.site), base)
        pred += 0.15 * by_hour.get(str(row.hour), base)
        pred += 0.05 * by_site_hour.get(str(row.site_hour), base)
        preds[idx] = np.clip(pred, 1e-6, 1.0 - 1e-6)

    out = pd.DataFrame(preds, columns=classes)
    out.insert(0, "row_id", sample["row_id"].values)
    out = out[sample.columns]
    out.to_csv("submission.csv", index=False)

    print("Wrote submission.csv")
    print("Shape:", out.shape)
    print("Prediction range:", float(preds.min()), float(preds.max()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
