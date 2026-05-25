from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from app.constants import SUBMISSION_COLUMNS


def _norm(v) -> str:
    if pd.isna(v):
        return "NA"
    s = str(v).strip()
    if not s or s.lower() in {"nan", "none", "null"}:
        return "NA"
    return s


def _yes_no_na(v: str) -> str:
    s = _norm(v).lower()
    if s in {"yes", "y", "true"}:
        return "Yes"
    if s in {"no", "n", "false"}:
        return "No"
    return "NA"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare submission-style labels from the 'Additional Extracted Data' sheet"
    )
    parser.add_argument("--xlsx", required=True, help="Path to PA_Business_Rules.xlsx")
    parser.add_argument(
        "--output",
        default="prepared_labels_from_additional.csv",
        help="Output CSV path",
    )
    args = parser.parse_args()

    xlsx_path = Path(args.xlsx)
    if not xlsx_path.exists():
        raise FileNotFoundError(f"XLSX not found: {xlsx_path}")

    df = pd.read_excel(xlsx_path, sheet_name="Additional Extracted Data", dtype=str, keep_default_na=False)
    df.columns = [str(c).strip() for c in df.columns]

    required = ["policy_id", "brand_id"]
    for col in required:
        if col not in df.columns:
            raise ValueError(f"Missing required column in Additional Extracted Data: {col}")

    out = pd.DataFrame()
    out["Filename"] = df["policy_id"].map(_norm)
    out["Brand"] = df["brand_id"].map(_norm)
    out["Age"] = df.get("param_age", "NA").map(_norm)
    out["Step Therapy Requirements Documented in Policy"] = "NA"
    out["Number of Steps through Brands"] = "NA"
    out["Number of Steps through Generic"] = "NA"
    out["Step through-Phototherapy"] = "NA"
    out["TB Test required"] = df.get("param_tb_test_required", "NA").map(_yes_no_na)
    out["Quantity Limits"] = df.get("param_quantity_limits", "NA").map(_norm)
    out["Specialist Types"] = df.get("param_specialist_types", "NA").map(_norm)
    out["Initial Authorization Duration(in-months)"] = df.get(
        "param_initial_authorization_duration", "NA"
    ).map(_norm)
    out["Reauthorization Duration(in-months)"] = df.get(
        "param_reauthorization_duration", "NA"
    ).map(_norm)
    out["Reauthorization Requirements Documented in Policy"] = df.get(
        "param_reauthorization_requirements_documented_in_policy", "NA"
    ).map(_norm)

    # Derived reauthorization-required flag from available fields.
    out["Reauthorization Required"] = out.apply(
        lambda r: (
            "Yes"
            if r["Reauthorization Duration(in-months)"] != "NA"
            or r["Reauthorization Requirements Documented in Policy"] != "NA"
            else "No"
        ),
        axis=1,
    )
    out["Access Score"] = "NA"

    for col in SUBMISSION_COLUMNS:
        if col not in out.columns:
            out[col] = "NA"
    out = out[SUBMISSION_COLUMNS].copy()
    out = out[(out["Filename"] != "NA") & (out["Brand"] != "NA")].reset_index(drop=True)
    out = out.drop_duplicates(subset=["Filename", "Brand"], keep="first").reset_index(drop=True)
    out.to_csv(args.output, index=False)
    print(f"Saved: {args.output}")
    print(f"Rows: {len(out)}")


if __name__ == "__main__":
    main()
