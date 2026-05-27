# BirdCLEF+ 2026 Local Build Plan

This repo is the local codebase. The intended workflow is:

1. Build and test code locally on this machine.
2. Upload only the final code bundle to Kaggle.
3. Run Kaggle once or twice to create `submission.csv`.

Kaggle is only the final runtime because the hidden test audio and submission system live there.

## Current Approach

Use Google's Perch model as a feature extractor, then train our own classifier for the BirdCLEF 234-label target space:

`5s audio window -> Perch embedding (1536 features) -> LightGBM One-vs-Rest -> submission.csv`

Your local Perch download is already extracted here:

`C:\Users\rasto\OneDrive\Desktop\kaggleclef2.0\models\perch_v2_cpu`

The local smoke test passed and produced a `(1, 1536)` embedding.

## Local Commands

Smoke test:

```powershell
$env:PYTHONPATH="src"
python -m birdclef2026.smoke_perch --data-dir birdclef-2026 --perch-model-dir models\perch_v2_cpu
```

Quick local training test, soundscape labels only:

```powershell
$env:PYTHONPATH="src"
python -m birdclef2026.train_perch_lgbm --data-dir birdclef-2026 --perch-model-dir models\perch_v2_cpu --out artifacts\perch_lgbm.pkl --n-estimators 40
```

Stronger local training, includes clip audio for better label coverage:

```powershell
$env:PYTHONPATH="src"
python -m birdclef2026.train_perch_lgbm --data-dir birdclef-2026 --perch-model-dir models\perch_v2_cpu --out artifacts\perch_lgbm.pkl --include-clips --clips-per-class 20
```

## Kaggle Final Command

After uploading this repo code as a Kaggle Dataset and adding the Perch model input, run:

```bash
python /kaggle/input/<code-dataset>/notebooks/perch_lgbm_submit.py --data-dir /kaggle/input/birdclef-2026 --include-clips --clips-per-class 20
```

The script auto-detects the Perch model under `/kaggle/input` and writes `submission.csv`.

## Three-Day Execution

Day 1:
- Confirm local Perch smoke test.
- Run a fast local train with `--n-estimators 40`.
- Upload code to Kaggle and make one valid submission.

Day 2:
- Run `--include-clips --clips-per-class 20`.
- Submit and compare score.
- If time allows, try `--clips-per-class 40`.

Day 3:
- Keep the best scoring version.
- Do one final Kaggle run from a clean notebook.
- Save version and submit before deadline.

