from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd

from app.constants import SUBMISSION_COLUMNS
from app.extractor import build_template_hints, extract_rows_from_documents
from app.key_utils import resolve_api_keys
from app.utils import build_output_frame

KEY_COLUMNS = ["Filename", "Brand"]
TEXT_COLUMNS = {
    "Step Therapy Requirements Documented in Policy",
    "Reauthorization Requirements Documented in Policy",
}
ACCESS_SCORE_COLUMN = "Access Score"


@dataclass
class SplitConfig:
    train_ratio: float
    val_ratio: float
    test_ratio: float
    seed: int


def _normalize_value(value) -> str:
    if pd.isna(value):
        return "NA"
    text = str(value).strip()
    if not text:
        return "NA"
    if text.lower() in {"nan", "none", "null"}:
        return "NA"
    return text


def _canonical(value) -> str:
    return _normalize_value(value).lower()


def _text_similarity_percent(a: str, b: str) -> float:
    return round(100.0 * SequenceMatcher(None, a, b).ratio(), 2)


def load_ground_truth(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Ground truth file not found: {path}")

    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
    elif path.suffix.lower() in {".xlsx", ".xlsm"}:
        try:
            df = pd.read_excel(path, sheet_name="Submissions", dtype=str, keep_default_na=False)
        except ValueError:
            df = pd.read_excel(path, dtype=str, keep_default_na=False)
    else:
        raise ValueError("Ground truth must be .csv or .xlsx/.xlsm")

    if "Filename" not in df.columns or "Brand" not in df.columns:
        raise ValueError("Ground truth must contain Filename and Brand columns")

    for col in SUBMISSION_COLUMNS:
        if col not in df.columns:
            df[col] = "NA"

    df = df[SUBMISSION_COLUMNS].copy()
    df["Filename"] = df["Filename"].map(_normalize_value)
    df["Brand"] = df["Brand"].map(_normalize_value)
    df = df[(df["Filename"] != "NA") & (df["Brand"] != "NA")]
    df = df.drop_duplicates(subset=KEY_COLUMNS, keep="first").reset_index(drop=True)

    # Require at least some labeled values beyond keys to avoid fake metrics.
    non_key_cols = [c for c in SUBMISSION_COLUMNS if c not in KEY_COLUMNS]
    labeled_mask = pd.Series(False, index=df.index)
    for col in non_key_cols:
        labeled_mask = labeled_mask | (df[col].map(_normalize_value) != "NA")
    labeled_rows = int(labeled_mask.sum())
    if labeled_rows == 0:
        raise ValueError(
            "Ground truth has no labeled target values beyond Filename/Brand. "
            "Fill true values first, then run evaluation."
        )

    return df


def split_filenames(filenames: list[str], cfg: SplitConfig) -> dict[str, list[str]]:
    unique_files = sorted(set(filenames))
    rng = random.Random(cfg.seed)
    rng.shuffle(unique_files)

    n = len(unique_files)
    if n == 0:
        return {"train": [], "val": [], "test": []}
    if n == 1:
        return {"train": unique_files, "val": [], "test": []}

    raw_train = int(round(n * cfg.train_ratio))
    raw_val = int(round(n * cfg.val_ratio))
    raw_test = n - raw_train - raw_val

    # Keep at least 1 test sample when possible.
    if raw_test <= 0 and n >= 2:
        raw_test = 1
        if raw_train > raw_val and raw_train > 1:
            raw_train -= 1
        elif raw_val > 0:
            raw_val -= 1

    if raw_train <= 0:
        raw_train = 1
    if raw_train + raw_val + raw_test > n:
        overflow = raw_train + raw_val + raw_test - n
        while overflow > 0 and raw_val > 0:
            raw_val -= 1
            overflow -= 1
        while overflow > 0 and raw_train > 1:
            raw_train -= 1
            overflow -= 1

    train_files = unique_files[:raw_train]
    val_files = unique_files[raw_train : raw_train + raw_val]
    test_files = unique_files[raw_train + raw_val :]
    return {"train": train_files, "val": val_files, "test": test_files}


def build_pdf_map(pdf_root: Path) -> dict[str, Path]:
    if not pdf_root.exists():
        raise FileNotFoundError(f"PDF root folder not found: {pdf_root}")
    mapping: dict[str, Path] = {}
    for pdf_path in pdf_root.rglob("*.pdf"):
        key = pdf_path.name
        if key not in mapping:
            mapping[key] = pdf_path
    return mapping


def collect_documents(pdf_map: dict[str, Path], filenames: list[str]) -> tuple[list[tuple[str, bytes]], list[str]]:
    documents: list[tuple[str, bytes]] = []
    missing: list[str] = []
    for filename in filenames:
        path = pdf_map.get(filename)
        if path is None:
            missing.append(filename)
            continue
        documents.append((filename, path.read_bytes()))
    return documents, missing


def evaluate_split(pred: pd.DataFrame, truth: pd.DataFrame) -> dict:
    pred = pred.copy()
    truth = truth.copy()
    pred["_k_file"] = pred["Filename"].map(_canonical)
    pred["_k_brand"] = pred["Brand"].map(_canonical)
    truth["_k_file"] = truth["Filename"].map(_canonical)
    truth["_k_brand"] = truth["Brand"].map(_canonical)

    merged = truth.merge(
        pred,
        on=["_k_file", "_k_brand"],
        how="left",
        suffixes=("_true", "_pred"),
    )

    total_rows = len(merged)
    matched_rows = int(merged["Filename_pred"].notna().sum()) if "Filename_pred" in merged.columns else 0

    metrics_by_column: dict[str, dict] = {}
    accuracy_values: list[float] = []

    for col in SUBMISSION_COLUMNS:
        if col in KEY_COLUMNS:
            continue

        true_col = f"{col}_true"
        pred_col = f"{col}_pred"
        if true_col not in merged.columns or pred_col not in merged.columns:
            continue

        if col == ACCESS_SCORE_COLUMN:
            true_num = pd.to_numeric(merged[true_col], errors="coerce")
            pred_num = pd.to_numeric(merged[pred_col], errors="coerce")
            valid = (~true_num.isna()) & (~pred_num.isna())
            if valid.any():
                mae = float((true_num[valid] - pred_num[valid]).abs().mean())
                within_10 = float(((true_num[valid] - pred_num[valid]).abs() <= 10).mean() * 100.0)
                metrics_by_column[col] = {
                    "metric": "mae",
                    "mae": round(mae, 4),
                    "within_10_percent": round(within_10, 2),
                    "count": int(valid.sum()),
                }
            continue

        if col in TEXT_COLUMNS:
            sims: list[float] = []
            valid_count = 0
            for true_v, pred_v in zip(merged[true_col], merged[pred_col], strict=False):
                a = _normalize_value(true_v)
                b = _normalize_value(pred_v)
                if a == "NA" and b == "NA":
                    sims.append(100.0)
                    valid_count += 1
                    continue
                if a == "NA" or b == "NA":
                    sims.append(0.0)
                    valid_count += 1
                    continue
                sims.append(_text_similarity_percent(a, b))
                valid_count += 1

            if valid_count:
                mean_sim = float(sum(sims) / len(sims))
                metrics_by_column[col] = {
                    "metric": "text_similarity",
                    "mean_similarity_percent": round(mean_sim, 2),
                    "count": valid_count,
                }
                accuracy_values.append(mean_sim / 100.0)
            continue

        matches = 0
        valid_count = 0
        for true_v, pred_v in zip(merged[true_col], merged[pred_col], strict=False):
            a = _canonical(true_v)
            b = _canonical(pred_v)
            if a == "na" and b == "na":
                matches += 1
            elif a == b:
                matches += 1
            valid_count += 1

        if valid_count:
            exact_acc = matches / valid_count
            metrics_by_column[col] = {
                "metric": "exact_match_accuracy",
                "accuracy_percent": round(exact_acc * 100.0, 2),
                "count": valid_count,
            }
            accuracy_values.append(exact_acc)

    overall_accuracy = round((sum(accuracy_values) / len(accuracy_values)) * 100.0, 2) if accuracy_values else 0.0
    row_coverage = round((matched_rows / total_rows) * 100.0, 2) if total_rows else 0.0

    return {
        "rows_in_ground_truth": total_rows,
        "rows_predicted": int(len(pred)),
        "row_coverage_percent": row_coverage,
        "overall_accuracy_percent": overall_accuracy,
        "metrics_by_column": metrics_by_column,
    }


def run_split(
    split_name: str,
    split_truth: pd.DataFrame,
    pdf_map: dict[str, Path],
    api_keys: list[str],
    model_name: str,
    output_dir: Path,
) -> dict:
    filenames = split_truth["Filename"].tolist()
    documents, missing = collect_documents(pdf_map, filenames)
    hints = build_template_hints(split_truth[KEY_COLUMNS].to_dict(orient="records"))

    if not documents:
        prediction_df = pd.DataFrame(columns=SUBMISSION_COLUMNS)
        extraction_warnings = [f"No PDFs found for split {split_name}."]
    else:
        rows, extraction_warnings = extract_rows_from_documents(
            documents=documents,
            api_keys=api_keys,
            model_name=model_name,
            template_hints=hints,
        )
        prediction_df = build_output_frame(rows)

    prediction_path = output_dir / f"predictions_{split_name}.csv"
    prediction_df.to_csv(prediction_path, index=False)

    metrics = evaluate_split(prediction_df, split_truth)
    metrics["split"] = split_name
    metrics["missing_pdfs"] = missing
    metrics["warnings"] = extraction_warnings
    metrics_path = output_dir / f"metrics_{split_name}.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train/Val/Test evaluation for PDF extraction pipeline")
    parser.add_argument("--ground-truth", required=True, help="Path to labeled CSV/XLSX with submission columns")
    parser.add_argument("--pdf-root", required=True, help="Folder containing policy PDFs")
    parser.add_argument("--model", default="gemini-2.5-flash", help="Gemini model name")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for split")
    parser.add_argument("--train-ratio", type=float, default=0.70, help="Train split ratio")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Validation split ratio")
    parser.add_argument("--test-ratio", type=float, default=0.15, help="Test split ratio")
    parser.add_argument("--api-key", default=None, help="Optional API key override")
    parser.add_argument("--output-dir", default="evaluation_output", help="Where evaluation files are saved")
    args = parser.parse_args()

    ratio_sum = args.train_ratio + args.val_ratio + args.test_ratio
    if abs(ratio_sum - 1.0) > 1e-6:
        raise ValueError("train-ratio + val-ratio + test-ratio must equal 1.0")

    project_root = Path(__file__).resolve().parent
    output_dir = project_root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    truth = load_ground_truth(Path(args.ground_truth))
    api_keys = resolve_api_keys(project_root, args.api_key)
    if not api_keys:
        raise ValueError(
            "No Gemini API key found. Add keys in gemini_keys.txt, set GEMINI_API_KEY/GEMINI_API_KEYS, "
            "or pass --api-key."
        )

    split_cfg = SplitConfig(
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )
    split_map = split_filenames(truth["Filename"].tolist(), split_cfg)
    pdf_map = build_pdf_map(Path(args.pdf_root))

    manifest = []
    for split_name, file_list in split_map.items():
        for filename in file_list:
            manifest.append({"split": split_name, "Filename": filename})
    pd.DataFrame(manifest).to_csv(output_dir / "split_manifest.csv", index=False)

    overall_report: dict[str, dict] = {}
    for split_name in ["train", "val", "test"]:
        split_files = split_map[split_name]
        split_truth = truth[truth["Filename"].isin(split_files)].copy()
        metrics = run_split(
            split_name=split_name,
            split_truth=split_truth,
            pdf_map=pdf_map,
            api_keys=api_keys,
            model_name=args.model,
            output_dir=output_dir,
        )
        overall_report[split_name] = metrics

    summary = {
        "model": args.model,
        "seed": args.seed,
        "split_sizes": {k: len(v) for k, v in split_map.items()},
        "train_overall_accuracy_percent": overall_report["train"]["overall_accuracy_percent"],
        "val_overall_accuracy_percent": overall_report["val"]["overall_accuracy_percent"],
        "test_overall_accuracy_percent": overall_report["test"]["overall_accuracy_percent"],
        "train_access_score_mae": overall_report["train"]["metrics_by_column"]
        .get(ACCESS_SCORE_COLUMN, {})
        .get("mae"),
        "val_access_score_mae": overall_report["val"]["metrics_by_column"].get(ACCESS_SCORE_COLUMN, {}).get("mae"),
        "test_access_score_mae": overall_report["test"]["metrics_by_column"].get(ACCESS_SCORE_COLUMN, {}).get("mae"),
    }
    summary_path = output_dir / "evaluation_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("Evaluation completed.")
    print(f"Output folder: {output_dir}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
