# PA Policy Intelligence (PDF -> result.csv)

This project extracts payer-policy parameters from PDF/ZIP uploads and generates a submission-ready `result.csv`.
It is designed to work for this dataset and also for new PDFs.

## What it does
- Upload one or more `.pdf` files or a `.zip` containing PDFs.
- Extract the required columns with Gemini structured output.
- Compute `Access Score` (0-100) using deterministic scoring logic.
- Optionally align output to a submission template (`.xlsx` or `.csv`).
- Download final `result.csv` from the web UI.

## Required API key
You need at least one **Gemini API key** (free tier is available in Google AI Studio):
- https://aistudio.google.com/apikey

You can provide keys in any of these ways:
1. `gemini_keys.txt` in project root (one key per line, supports multiple keys for fallback)
2. `GEMINI_API_KEY` environment variable
3. `GEMINI_API_KEYS` environment variable (comma-separated)
4. Optional UI override key (Advanced section)

## Setup
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run
```powershell
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Open: `http://127.0.0.1:8000`

## Usage
1. Keep your key in `gemini_keys.txt` or env var (recommended).
2. Keep model as `gemini-2.5-flash` (or change if needed).
3. Upload PDFs or ZIP.
4. (Optional) Upload submission template file (`PA_Business_Rules.xlsx` or CSV with Filename/Brand).
5. Click **Process** and download CSV.

## Train/Val/Test evaluation (recommended)
Use this when you have labeled ground truth and want measurable accuracy.

```powershell
python evaluate_model.py ^
  --ground-truth "C:\path\to\ground_truth.xlsx" ^
  --pdf-root "C:\path\to\pdf_folder" ^
  --model "gemini-2.5-flash" ^
  --seed 42 ^
  --train-ratio 0.70 ^
  --val-ratio 0.15 ^
  --test-ratio 0.15
```

Outputs are saved in `evaluation_output/`:
- `split_manifest.csv`
- `predictions_train.csv`, `predictions_val.csv`, `predictions_test.csv`
- `metrics_train.json`, `metrics_val.json`, `metrics_test.json`
- `evaluation_summary.json`

## Build a local trainable model (Accuracy + F1)
This creates a reusable local model artifact from labeled PDFs and reports train/val/test Accuracy and Macro-F1.

```powershell
python build_local_model.py ^
  --labels "C:\path\to\ground_truth.xlsx" ^
  --pdf-root "C:\path\to\pdf_folder" ^
  --seed 42 ^
  --train-ratio 0.70 ^
  --test-ratio 0.30 ^
  --output-dir "model_output"
```

Default behavior is strict `70/30` train/test split with no leakage (split by filename).
To enable train/val/test, add:

```powershell
--use-validation --val-ratio 0.15 --test-ratio 0.15
```

Outputs:
- `model_output/local_pdf_model.joblib`
- `model_output/split_manifest.csv`
- `model_output/predictions_train.csv`, `predictions_test.csv` (and val files when validation is enabled)
- `model_output/metrics_train.json`, `metrics_test.json` (and val metrics when validation is enabled)
- `model_output/training_summary.json`

### If your `Submissions` sheet is mostly empty
You can create a partial labeled file from `Additional Extracted Data` first:

```powershell
python prepare_labels_from_additional.py ^
  --xlsx "C:\path\to\PA_Business_Rules.xlsx" ^
  --output "prepared_labels_from_additional.csv"
```

Then train using that CSV as `--labels`.

## Output
Generated files are saved under:
- `output/<job_id>/result.csv`

## Notes
- If a PDF has multiple brands, one row is generated per brand.
- Missing values are filled as `NA`.
- If one key fails with invalid/quota/rate-limit issues, the app automatically tries the next configured key.
