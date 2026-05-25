from __future__ import annotations

import re


def _is_yes(value: str) -> bool:
    return str(value).strip().lower() == "yes"


def _is_na(value: str) -> bool:
    return str(value).strip().upper() in {"", "NA", "N/A", "NONE", "UNSPECIFIED"}


def _extract_first_int(text: str) -> int | None:
    matches = re.findall(r"\d+", str(text))
    if not matches:
        return None
    return int(matches[0])


def _step_count(value: str) -> int:
    if _is_na(value):
        return 0
    n = _extract_first_int(value)
    if n is None:
        return 1
    return max(n, 0)


def compute_access_score(row: dict[str, str]) -> int:
    score = 100

    brand_steps = _step_count(row.get("Number of Steps through Brands", "NA"))
    generic_steps = _step_count(row.get("Number of Steps through Generic", "NA"))

    score -= brand_steps * 12
    score -= generic_steps * 7

    if _is_yes(row.get("Step through-Phototherapy", "NA")):
        score -= 8
    if _is_yes(row.get("TB Test required", "NA")):
        score -= 6

    specialist_types = str(row.get("Specialist Types", "NA")).strip()
    if not _is_na(specialist_types):
        score -= 7

    quantity_limits = str(row.get("Quantity Limits", "NA")).strip()
    if not _is_na(quantity_limits):
        score -= 8

    age_value = str(row.get("Age", "NA")).strip().lower()
    if age_value not in {"na", "n/a", "fda labelled age", "fda labeled age"}:
        age_num = _extract_first_int(age_value)
        if age_num is not None and age_num > 18:
            score -= 12
        elif age_num is not None and age_num >= 18:
            score -= 4
        elif age_num is not None and age_num < 12:
            score += 2

    init_months = _extract_first_int(str(row.get("Initial Authorization Duration(in-months)", "")))
    if init_months is None:
        score -= 4
    elif init_months < 6:
        score -= 10
    elif init_months == 6:
        score -= 6
    elif init_months >= 12:
        score -= 1

    reauth_required = str(row.get("Reauthorization Required", "NA")).strip().lower()
    if reauth_required == "yes":
        score -= 8
    elif reauth_required == "no":
        score += 2

    reauth_months = _extract_first_int(str(row.get("Reauthorization Duration(in-months)", "")))
    if reauth_months is None and reauth_required == "yes":
        score -= 3
    elif reauth_months is not None and reauth_months < 12:
        score -= 4

    policy_text = " ".join(
        [
            str(row.get("Step Therapy Requirements Documented in Policy", "")),
            str(row.get("Reauthorization Requirements Documented in Policy", "")),
        ]
    ).lower()
    denial_markers = [
        "not covered",
        "deny",
        "excluded",
        "contraindication to all",
    ]
    if any(marker in policy_text for marker in denial_markers):
        score = min(score, 20)

    score = max(0, min(100, int(round(score))))

    if score <= 10:
        return 0
    if score <= 35:
        return 25
    if score <= 62:
        return 50
    if score <= 85:
        return 75
    return 100
