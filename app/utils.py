from __future__ import annotations

import io
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import pandas as pd

from .constants import SUBMISSION_COLUMNS


def flatten_pdf_uploads(files: Iterable[tuple[str, bytes]]) -> tuple[list[tuple[str, bytes]], list[str]]:
    documents: list[tuple[str, bytes]] = []
    warnings: list[str] = []

    name_count: dict[str, int] = defaultdict(int)

    def unique_name(name: str) -> str:
        base = Path(name).name
        stem = Path(base).stem
        suffix = Path(base).suffix or ".pdf"
        key = base.lower()
        name_count[key] += 1
        if name_count[key] == 1:
            return base
        return f"{stem}_{name_count[key]}{suffix}"

    for name, payload in files:
        lower = name.lower()
        if lower.endswith(".pdf"):
            documents.append((unique_name(name), payload))
            continue

        if lower.endswith(".zip"):
            try:
                with zipfile.ZipFile(io.BytesIO(payload)) as zf:
                    for info in zf.infolist():
                        if info.is_dir():
                            continue
                        if not info.filename.lower().endswith(".pdf"):
                            continue
                        with zf.open(info, "r") as f:
                            documents.append((unique_name(Path(info.filename).name), f.read()))
            except Exception as exc:  # noqa: BLE001
                warnings.append(f"Could not read ZIP file {name}: {exc}")
            continue

        warnings.append(f"Skipped unsupported file: {name}")

    return documents, warnings


def load_template_pairs(template_name: str, payload: bytes) -> pd.DataFrame:
    lower = template_name.lower()

    if lower.endswith(".csv"):
        df = pd.read_csv(io.BytesIO(payload), dtype=str)
    elif lower.endswith(".xlsx") or lower.endswith(".xlsm"):
        try:
            df = pd.read_excel(io.BytesIO(payload), sheet_name="Submissions", dtype=str)
        except ValueError:
            df = pd.read_excel(io.BytesIO(payload), dtype=str)
    else:
        raise ValueError("Template must be CSV or XLSX")

    if "Filename" not in df.columns or "Brand" not in df.columns:
        df = df.iloc[:, :2].copy()
        df.columns = ["Filename", "Brand"]

    out = df[["Filename", "Brand"]].copy()
    out["Filename"] = out["Filename"].astype(str).str.strip()
    out["Brand"] = out["Brand"].astype(str).str.strip()

    out = out[
        (out["Filename"] != "")
        & (out["Brand"] != "")
        & (~out["Filename"].str.lower().eq("nan"))
        & (~out["Brand"].str.lower().eq("nan"))
    ]
    out = out[~out["Filename"].str.lower().eq("filename")]
    out = out.reset_index(drop=True)
    return out


def build_output_frame(rows: list[dict]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=SUBMISSION_COLUMNS)

    df = pd.DataFrame(rows)
    for col in SUBMISSION_COLUMNS:
        if col not in df.columns:
            df[col] = "NA"
    df = df[SUBMISSION_COLUMNS]
    return df


def align_to_template(template_pairs: pd.DataFrame, extracted_df: pd.DataFrame) -> pd.DataFrame:
    if extracted_df.empty:
        aligned = template_pairs.copy()
        for col in SUBMISSION_COLUMNS:
            if col not in aligned.columns:
                aligned[col] = "NA"
        aligned["Access Score"] = aligned["Access Score"].fillna(0)
        return aligned[SUBMISSION_COLUMNS]

    key_cols = ["Filename", "Brand"]

    tmp = extracted_df.copy()
    tmp["_k_file"] = tmp["Filename"].str.lower().str.strip()
    tmp["_k_brand"] = tmp["Brand"].str.lower().str.strip()

    template = template_pairs.copy()
    template["_k_file"] = template["Filename"].str.lower().str.strip()
    template["_k_brand"] = template["Brand"].str.lower().str.strip()

    merged = template.merge(
        tmp.drop(columns=key_cols),
        how="left",
        on=["_k_file", "_k_brand"],
        suffixes=("", "_extracted"),
    )

    for col in SUBMISSION_COLUMNS:
        if col in {"Filename", "Brand"}:
            continue
        if col not in merged.columns:
            merged[col] = "NA"

    merged = merged.drop(columns=["_k_file", "_k_brand"])
    merged["Access Score"] = merged["Access Score"].fillna(0).astype(int)
    merged = merged[SUBMISSION_COLUMNS]
    return merged
