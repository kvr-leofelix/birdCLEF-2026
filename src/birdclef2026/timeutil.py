from __future__ import annotations

import re


_HMS_RE = re.compile(r"^(?P<h>\d{2}):(?P<m>\d{2}):(?P<s>\d{2})$")


def hms_to_seconds(hms: str) -> int:
    match = _HMS_RE.match(hms.strip())
    if not match:
        raise ValueError(f"Invalid timestamp (expected HH:MM:SS): {hms!r}")
    hours = int(match.group("h"))
    minutes = int(match.group("m"))
    seconds = int(match.group("s"))
    return hours * 3600 + minutes * 60 + seconds


def make_row_id(filename: str, end_seconds: int) -> str:
    stem = filename.rsplit(".", 1)[0]
    return f"{stem}_{int(end_seconds)}"

