from __future__ import annotations

import re

NA_TOKEN = "NA"

SUBMISSION_COLUMNS = [
    "Filename",
    "Brand",
    "Age",
    "Step Therapy Requirements Documented in Policy",
    "Number of Steps through Brands",
    "Number of Steps through Generic",
    "Step through-Phototherapy",
    "TB Test required",
    "Quantity Limits",
    "Specialist Types",
    "Initial Authorization Duration(in-months)",
    "Reauthorization Duration(in-months)",
    "Reauthorization Required",
    "Reauthorization Requirements Documented in Policy",
    "Access Score",
]

KNOWN_BRANDS = {
    "ACITRETIN",
    "AMJEVITA",
    "AVSOLA",
    "BIMZELX",
    "CIMZIA",
    "COSENTYX",
    "CYCLOSPORINE",
    "CYLTEZO",
    "ENBREL",
    "HUMIRA",
    "HYRIMOZ",
    "IDACIO",
    "ILUMYA",
    "INFLECTRA",
    "HULIO",
    "METHOTREXATE",
    "OTEZLA",
    "REMICADE",
    "RENFLEXIS",
    "SILIQ",
    "SKYRIZI",
    "SOTYKTU",
    "STELARA",
    "TALTZ",
    "TREMFYA",
    "VTAMA",
    "YUFLYMA",
    "YUSIMRY",
    "ZORYVE",
    "WEZLANA",
    "SELARSDI",
    "YESINTEK",
    "PSYCHIVA",
    "QUALLENT",
    "STEQEYMA",
    "OTULFI",
}


def normalize_brand(raw_brand: str) -> str:
    if not raw_brand:
        return NA_TOKEN
    cleaned = re.sub(r"\s+", " ", raw_brand).strip().upper()
    cleaned = cleaned.replace("/", " ")
    cleaned = cleaned.replace("-", " ")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    if cleaned in KNOWN_BRANDS:
        return cleaned

    tokens = cleaned.split()
    for token in tokens:
        if token in KNOWN_BRANDS:
            return token

    return cleaned


def clean_text(value: str | None) -> str:
    if value is None:
        return NA_TOKEN
    text = str(value).strip()
    if not text:
        return NA_TOKEN
    return text
