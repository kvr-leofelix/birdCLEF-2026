from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .timeutil import hms_to_seconds, make_row_id


@dataclass(frozen=True)
class SoundscapeLabelRow:
    filename: str
    start_seconds: int
    end_seconds: int
    labels: list[str]

    @property
    def row_id(self) -> str:
        return make_row_id(self.filename, self.end_seconds)


def load_soundscape_labels(csv_path: str | Path) -> list[SoundscapeLabelRow]:
    df = pd.read_csv(csv_path)
    rows: list[SoundscapeLabelRow] = []
    for r in df.itertuples(index=False):
        labels = str(r.primary_label).split(";")
        labels = [x.strip() for x in labels if x.strip()]
        rows.append(
            SoundscapeLabelRow(
                filename=str(r.filename),
                start_seconds=hms_to_seconds(str(r.start)),
                end_seconds=hms_to_seconds(str(r.end)),
                labels=labels,
            )
        )
    return rows


def build_multihot(rows: list[SoundscapeLabelRow], label_columns: list[str]) -> np.ndarray:
    index = {c: i for i, c in enumerate(label_columns)}
    y = np.zeros((len(rows), len(label_columns)), dtype=np.float32)
    for i, row in enumerate(rows):
        for lab in row.labels:
            j = index.get(lab)
            if j is not None:
                y[i, j] = 1.0
    return y

