from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import NearestNeighbors

from app.constants import SUBMISSION_COLUMNS

KEY_COLUMNS = ["Filename", "Brand"]
LONG_TEXT_COLUMNS = {
    "Step Therapy Requirements Documented in Policy",
    "Reauthorization Requirements Documented in Policy",
}
TARGET_COLUMNS = [c for c in SUBMISSION_COLUMNS if c not in KEY_COLUMNS]


@dataclass
class SplitConfig:
    train_ratio: float
    test_ratio: float
    seed: int
    use_validation: bool = False
    val_ratio: float = 0.0


def _normalize(value: Any) -> str:
    if pd.isna(value):
        return "NA"
    text = str(value).strip()
    if not text:
        return "NA"
    if text.lower() in {"nan", "none", "null"}:
        return "NA"
    return text


def load_labels(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Labels file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
    elif suffix in {".xlsx", ".xlsm"}:
        try:
            df = pd.read_excel(path, sheet_name="Submissions", dtype=str, keep_default_na=False)
        except ValueError:
            df = pd.read_excel(path, dtype=str, keep_default_na=False)
    else:
        raise ValueError("Labels file must be .csv or .xlsx/.xlsm")

    if "Filename" not in df.columns or "Brand" not in df.columns:
        raise ValueError("Labels must contain Filename and Brand columns")

    for col in SUBMISSION_COLUMNS:
        if col not in df.columns:
            df[col] = "NA"

    df = df[SUBMISSION_COLUMNS].copy()
    for col in SUBMISSION_COLUMNS:
        df[col] = df[col].map(_normalize)

    df = df[(df["Filename"] != "NA") & (df["Brand"] != "NA")].reset_index(drop=True)

    non_key_cols = [c for c in SUBMISSION_COLUMNS if c not in KEY_COLUMNS]
    has_labels = (df[non_key_cols] != "NA").any(axis=1)
    if int(has_labels.sum()) == 0:
        raise ValueError(
            "No target labels found beyond Filename/Brand. Populate labeled columns first."
        )

    return df


def build_pdf_map(pdf_root: Path) -> dict[str, Path]:
    if not pdf_root.exists():
        raise FileNotFoundError(f"PDF root not found: {pdf_root}")
    mapping: dict[str, Path] = {}
    for p in pdf_root.rglob("*.pdf"):
        if p.name not in mapping:
            mapping[p.name] = p
    return mapping


def extract_pdf_text(pdf_path: Path, max_chars: int = 35000) -> str:
    try:
        reader = PdfReader(str(pdf_path))
        parts: list[str] = []
        for page in reader.pages:
            txt = page.extract_text() or ""
            if txt:
                parts.append(txt)
            if sum(len(x) for x in parts) >= max_chars:
                break
        text = "\n".join(parts)
    except Exception:
        text = ""
    text = " ".join(text.split())
    if not text:
        text = "NO_TEXT"
    return text[:max_chars]


def split_files(filenames: list[str], cfg: SplitConfig) -> dict[str, list[str]]:
    files = sorted(set(filenames))
    rng = random.Random(cfg.seed)
    rng.shuffle(files)

    n = len(files)
    if n == 0:
        return {"train": [], "val": [], "test": []}
    if n == 1:
        return {"train": files, "val": [], "test": []}

    n_train = int(round(n * cfg.train_ratio))
    n_val = int(round(n * cfg.val_ratio)) if cfg.use_validation else 0
    n_test = n - n_train - n_val

    if n_test <= 0 and n >= 2:
        n_test = 1
        if n_train > n_val and n_train > 1:
            n_train -= 1
        elif n_val > 0:
            n_val -= 1

    if n_train <= 0:
        n_train = 1

    if n_train + n_val + n_test > n:
        overflow = n_train + n_val + n_test - n
        while overflow > 0 and n_val > 0:
            n_val -= 1
            overflow -= 1
        while overflow > 0 and n_train > 1:
            n_train -= 1
            overflow -= 1

    return {
        "train": files[:n_train],
        "val": files[n_train : n_train + n_val],
        "test": files[n_train + n_val :],
    }


def attach_text(df: pd.DataFrame, pdf_map: dict[str, Path]) -> tuple[pd.DataFrame, list[str]]:
    texts: list[str] = []
    missing: list[str] = []
    cache: dict[str, str] = {}
    for _, row in df.iterrows():
        fname = row["Filename"]
        brand = row["Brand"]
        if fname not in pdf_map:
            missing.append(fname)
            texts.append(f"BRAND {brand} NO_PDF_FOUND")
            continue
        if fname not in cache:
            cache[fname] = extract_pdf_text(pdf_map[fname])
        texts.append(f"BRAND {brand}\n{cache[fname]}")

    out = df.copy()
    out["__text__"] = texts
    return out, sorted(set(missing))


def build_and_train_models(train_df: pd.DataFrame) -> dict[str, Any]:
    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=2,
        max_features=50000,
    )
    x_train = vectorizer.fit_transform(train_df["__text__"].tolist())

    models: dict[str, Any] = {"vectorizer": vectorizer, "columns": TARGET_COLUMNS, "predictors": {}}
    train_indices = np.arange(x_train.shape[0])

    for col in TARGET_COLUMNS:
        y = train_df[col].map(_normalize).tolist()
        classes = sorted(set(y))

        if len(classes) == 1:
            models["predictors"][col] = {
                "type": "constant",
                "value": classes[0],
            }
            continue

        if col in LONG_TEXT_COLUMNS:
            nn = NearestNeighbors(n_neighbors=1, metric="cosine")
            nn.fit(x_train)
            models["predictors"][col] = {
                "type": "retrieval",
                "nn": nn,
                "targets": y,
                "train_indices": train_indices,
            }
            continue

        clf = LogisticRegression(
            max_iter=1200,
            class_weight="balanced",
            n_jobs=None,
        )
        clf.fit(x_train, y)
        models["predictors"][col] = {
            "type": "classifier",
            "model": clf,
        }

    return models


def predict_with_models(models: dict[str, Any], df: pd.DataFrame) -> pd.DataFrame:
    vectorizer: TfidfVectorizer = models["vectorizer"]
    x = vectorizer.transform(df["__text__"].tolist())

    out = df[KEY_COLUMNS].copy()
    for col in TARGET_COLUMNS:
        meta = models["predictors"][col]
        ptype = meta["type"]
        if ptype == "constant":
            out[col] = meta["value"]
        elif ptype == "classifier":
            out[col] = meta["model"].predict(x)
        elif ptype == "retrieval":
            distances, indices = meta["nn"].kneighbors(x, n_neighbors=1)
            mapped = []
            for idx in indices[:, 0]:
                mapped.append(meta["targets"][int(idx)])
            out[col] = mapped
        else:
            out[col] = "NA"

    for col in SUBMISSION_COLUMNS:
        if col not in out.columns:
            out[col] = "NA"
    out = out[SUBMISSION_COLUMNS]
    for col in SUBMISSION_COLUMNS:
        out[col] = out[col].map(_normalize)
    return out


def evaluate_split(truth_df: pd.DataFrame, pred_df: pd.DataFrame) -> dict[str, Any]:
    t = truth_df.copy()
    p = pred_df.copy()
    t["_k_file"] = t["Filename"].str.lower().str.strip()
    t["_k_brand"] = t["Brand"].str.lower().str.strip()
    p["_k_file"] = p["Filename"].str.lower().str.strip()
    p["_k_brand"] = p["Brand"].str.lower().str.strip()

    merged = t.merge(p, on=["_k_file", "_k_brand"], how="left", suffixes=("_true", "_pred"))
    metrics: dict[str, Any] = {}
    accuracy_values: list[float] = []
    f1_values: list[float] = []

    for col in TARGET_COLUMNS:
        true_col = f"{col}_true"
        pred_col = f"{col}_pred"
        if true_col not in merged.columns or pred_col not in merged.columns:
            continue

        true_series = merged[true_col].map(_normalize)
        pred_series = merged[pred_col].map(_normalize)

        # Evaluate only where ground truth is actually labeled.
        mask = true_series != "NA"
        if int(mask.sum()) == 0:
            continue

        y_true = true_series[mask].tolist()
        y_pred = pred_series[mask].tolist()

        acc = float(accuracy_score(y_true, y_pred))
        try:
            f1m = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        except Exception:
            f1m = 0.0

        metrics[col] = {
            "accuracy_percent": round(acc * 100.0, 2),
            "f1_macro_percent": round(f1m * 100.0, 2),
            "support": int(len(y_true)),
        }
        accuracy_values.append(acc)
        f1_values.append(f1m)

    overall_acc = round((sum(accuracy_values) / len(accuracy_values)) * 100.0, 2) if accuracy_values else 0.0
    overall_f1 = round((sum(f1_values) / len(f1_values)) * 100.0, 2) if f1_values else 0.0

    return {
        "rows": int(len(merged)),
        "overall_accuracy_percent": overall_acc,
        "overall_f1_macro_percent": overall_f1,
        "by_column": metrics,
    }


def assert_no_leakage(split: dict[str, list[str]]) -> None:
    train = set(split.get("train", []))
    val = set(split.get("val", []))
    test = set(split.get("test", []))
    overlaps = {
        "train_val_overlap": sorted(train & val),
        "train_test_overlap": sorted(train & test),
        "val_test_overlap": sorted(val & test),
    }
    for name, items in overlaps.items():
        if items:
            raise ValueError(f"Data leakage detected: {name} has {len(items)} overlapping filenames.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a local trainable PDF->parameter model")
    parser.add_argument("--labels", required=True, help="Labeled CSV/XLSX with submission columns")
    parser.add_argument("--pdf-root", required=True, help="Root folder that contains PDFs")
    parser.add_argument("--output-dir", default="model_output", help="Output folder for artifacts and reports")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--test-ratio", type=float, default=0.30)
    parser.add_argument(
        "--use-validation",
        action="store_true",
        help="Enable validation split (default pipeline is strict train/test only).",
    )
    parser.add_argument("--val-ratio", type=float, default=0.0)
    args = parser.parse_args()

    if args.use_validation:
        if abs((args.train_ratio + args.val_ratio + args.test_ratio) - 1.0) > 1e-6:
            raise ValueError("train-ratio + val-ratio + test-ratio must equal 1.0 when validation is enabled.")
    else:
        if abs((args.train_ratio + args.test_ratio) - 1.0) > 1e-6:
            raise ValueError("train-ratio + test-ratio must equal 1.0 for train/test split.")
        args.val_ratio = 0.0

    root = Path(__file__).resolve().parent
    out_dir = root / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    labels_df = load_labels(Path(args.labels))
    pdf_map = build_pdf_map(Path(args.pdf_root))

    # Keep only rows whose PDF exists so model learns from real document text.
    labels_df = labels_df[labels_df["Filename"].isin(set(pdf_map.keys()))].copy().reset_index(drop=True)
    if labels_df.empty:
        raise ValueError(
            "No overlap between labeled filenames and PDFs in --pdf-root. "
            "Provide matching labels and PDFs to train a real model."
        )

    split_cfg = SplitConfig(
        train_ratio=args.train_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        use_validation=args.use_validation,
        val_ratio=args.val_ratio,
    )
    split = split_files(labels_df["Filename"].tolist(), split_cfg)
    assert_no_leakage(split)

    manifest_rows = []
    for split_name, files in split.items():
        for fname in files:
            manifest_rows.append({"split": split_name, "Filename": fname})
    pd.DataFrame(manifest_rows).to_csv(out_dir / "split_manifest.csv", index=False)

    reports: dict[str, Any] = {}
    split_data: dict[str, pd.DataFrame] = {}
    missing_by_split: dict[str, list[str]] = {}

    eval_splits = ["train", "val", "test"] if args.use_validation else ["train", "test"]

    for split_name in eval_splits:
        files = split[split_name]
        part = labels_df[labels_df["Filename"].isin(files)].copy().reset_index(drop=True)
        part, missing = attach_text(part, pdf_map)
        split_data[split_name] = part
        missing_by_split[split_name] = missing

    model_artifact = build_and_train_models(split_data["train"])
    artifact_path = out_dir / "local_pdf_model.joblib"
    joblib.dump(model_artifact, artifact_path)

    for split_name in eval_splits:
        truth = split_data[split_name].copy()
        pred = predict_with_models(model_artifact, truth)
        pred.to_csv(out_dir / f"predictions_{split_name}.csv", index=False)
        report = evaluate_split(truth_df=truth, pred_df=pred)
        report["missing_pdfs"] = missing_by_split[split_name]
        reports[split_name] = report
        (out_dir / f"metrics_{split_name}.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )

    summary = {
        "seed": args.seed,
        "split_mode": "train_val_test" if args.use_validation else "train_test",
        "split_sizes": {k: len(v) for k, v in split.items()},
        "train_overall_accuracy_percent": reports["train"]["overall_accuracy_percent"],
        "train_overall_f1_macro_percent": reports["train"]["overall_f1_macro_percent"],
        "test_overall_accuracy_percent": reports["test"]["overall_accuracy_percent"],
        "test_overall_f1_macro_percent": reports["test"]["overall_f1_macro_percent"],
        "artifact_path": str(artifact_path),
        "no_leakage_verified": True,
    }
    if args.use_validation:
        summary["val_overall_accuracy_percent"] = reports["val"]["overall_accuracy_percent"]
        summary["val_overall_f1_macro_percent"] = reports["val"]["overall_f1_macro_percent"]

    (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Local model training completed.")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
