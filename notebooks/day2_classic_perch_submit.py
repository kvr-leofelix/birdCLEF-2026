from __future__ import annotations

import glob
import pathlib
import shutil
import subprocess
import sys


def first_or_raise(pattern: str, message: str) -> str:
    matches = sorted(glob.glob(pattern, recursive=True))
    print(pattern, "->", matches[:5])
    if not matches:
        raise FileNotFoundError(message)
    return matches[-1]


def main() -> int:
    sample_path = first_or_raise(
        "/kaggle/input/**/sample_submission.csv",
        "BirdCLEF competition dataset is not attached.",
    )
    data_dir = pathlib.Path(sample_path).parent

    script_path = first_or_raise(
        "/kaggle/input/**/notebooks/perch_lgbm_submit.py",
        "Code dataset containing notebooks/perch_lgbm_submit.py is not attached.",
    )
    input_code_dir = pathlib.Path(script_path).parents[1]
    work_code_dir = pathlib.Path("/kaggle/working/day2_code")
    if work_code_dir.exists():
        shutil.rmtree(work_code_dir)
    shutil.copytree(input_code_dir, work_code_dir)

    model_dir = first_or_raise(
        "/kaggle/input/models/google/bird-vocalization-classifier/tensorflow2/bird-vocalization-classifier/*",
        "Perch bird-vocalization-classifier model is not attached.",
    )

    run_script = work_code_dir / "notebooks" / "perch_lgbm_submit.py"
    cmd = [
        sys.executable,
        str(run_script),
        "--data-dir",
        str(data_dir),
        "--perch-model-dir",
        model_dir,
        "--out",
        "/kaggle/working/submission.csv",
    ]
    print("Running:", " ".join(cmd))
    subprocess.check_call(cmd)

    out_path = pathlib.Path("/kaggle/working/submission.csv")
    if not out_path.exists():
        raise FileNotFoundError("submission.csv was not created")
    print("Created:", out_path, "size:", out_path.stat().st_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

