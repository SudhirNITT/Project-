from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import defaultdict

from google import genai
from google.genai import types

from .constants import NA_TOKEN, clean_text, normalize_brand
from .prompting import build_extraction_prompt
from .scoring import compute_access_score
from .schemas import ExtractedResponse

MAX_PARALLEL_DOC_WORKERS = 3
RETRIES_PER_KEY = 2
MAX_WAIT_RETRY_SECONDS = 8

QUOTA_ERROR_MARKERS = (
    "resource_exhausted",
    "quota",
    "rate limit",
    "too many requests",
)
KEY_ERROR_MARKERS = (
    "api_key_invalid",
    "api key not valid",
    "invalid api key",
    "permission_denied",
    "expired",
)


def _normalize_yes_no_na(value: str) -> str:
    v = str(value).strip().lower()
    if v in {"yes", "y", "true"}:
        return "Yes"
    if v in {"no", "n", "false"}:
        return "No"
    if v in {"", "na", "n/a", "none", "unspecified"}:
        return NA_TOKEN
    return value


def _extract_json_text(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?", "", stripped).strip()
        stripped = re.sub(r"```$", "", stripped).strip()

    start = stripped.find("{")
    end = stripped.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("Model response did not contain a JSON object.")
    return stripped[start : end + 1]


def _is_quota_error(error_text: str) -> bool:
    normalized = error_text.lower()
    return any(marker in normalized for marker in QUOTA_ERROR_MARKERS)


def _is_key_or_quota_error(error_text: str) -> bool:
    normalized = error_text.lower()
    return any(marker in normalized for marker in KEY_ERROR_MARKERS) or _is_quota_error(error_text)


def _extract_retry_seconds(error_text: str) -> int | None:
    m = re.search(r"retry in\\s+([0-9]+(?:\\.[0-9]+)?)s", error_text, flags=re.IGNORECASE)
    if m:
        return max(1, int(float(m.group(1))))
    m = re.search(r"['\\\"]retryDelay['\\\"]\\s*:\\s*['\\\"]([0-9]+)s['\\\"]", error_text)
    if m:
        return max(1, int(m.group(1)))
    return None


def _compact_error(error_text: str, max_len: int = 220) -> str:
    clean = " ".join(error_text.split())
    return clean if len(clean) <= max_len else clean[: max_len - 3] + "..."


def _get_model_candidates(model_name: str) -> list[str]:
    # Automatic fallback for better throughput/quota tolerance on free tier.
    preferred = model_name.strip()
    candidates = [preferred]
    if preferred == "gemini-2.5-flash":
        candidates.append("gemini-2.5-flash-lite")
    return candidates


def _record_to_row(filename: str, record) -> dict[str, str | int]:
    row: dict[str, str | int] = {
        "Filename": filename,
        "Brand": normalize_brand(record.brand),
        "Age": clean_text(record.age),
        "Step Therapy Requirements Documented in Policy": clean_text(
            record.step_therapy_requirements_documented_in_policy
        ),
        "Number of Steps through Brands": clean_text(record.number_of_steps_through_brands),
        "Number of Steps through Generic": clean_text(record.number_of_steps_through_generic),
        "Step through-Phototherapy": _normalize_yes_no_na(record.step_through_phototherapy),
        "TB Test required": _normalize_yes_no_na(record.tb_test_required),
        "Quantity Limits": clean_text(record.quantity_limits),
        "Specialist Types": clean_text(record.specialist_types),
        "Initial Authorization Duration(in-months)": clean_text(
            record.initial_authorization_duration_in_months
        ),
        "Reauthorization Duration(in-months)": clean_text(record.reauthorization_duration_in_months),
        "Reauthorization Required": _normalize_yes_no_na(record.reauthorization_required),
        "Reauthorization Requirements Documented in Policy": clean_text(
            record.reauthorization_requirements_documented_in_policy
        ),
    }

    reauth_required = row["Reauthorization Required"]
    if reauth_required == "NA":
        has_reauth_data = (
            row["Reauthorization Duration(in-months)"] != NA_TOKEN
            or row["Reauthorization Requirements Documented in Policy"] != NA_TOKEN
        )
        row["Reauthorization Required"] = "Yes" if has_reauth_data else "No"

    row["Access Score"] = compute_access_score(row)
    return row


def extract_rows_from_documents(
    documents: list[tuple[str, bytes]],
    api_keys: list[str],
    model_name: str,
    template_hints: dict[str, list[str]] | None = None,
) -> tuple[list[dict], list[str]]:
    all_rows: list[dict] = []
    warnings: list[str] = []

    def _process_one(filename: str, payload: bytes) -> tuple[list[dict], list[str]]:
        local_rows: list[dict] = []
        local_warnings: list[str] = []

        hints = template_hints.get(filename, []) if template_hints else []
        prompt = build_extraction_prompt(filename, hints)

        config = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=ExtractedResponse,
            temperature=0,
        )

        parsed = None
        used_model = model_name
        key_attempt_errors: list[str] = []
        model_candidates = _get_model_candidates(model_name)

        for model_idx, current_model in enumerate(model_candidates, start=1):
            for key_idx, api_key in enumerate(api_keys, start=1):
                client = genai.Client(api_key=api_key)
                last_exc: Exception | None = None

                for _ in range(RETRIES_PER_KEY):
                    try:
                        response = client.models.generate_content(
                            model=current_model,
                            contents=[
                                types.Part.from_bytes(data=payload, mime_type="application/pdf"),
                                types.Part.from_text(text=prompt),
                            ],
                            config=config,
                        )
                        if response.parsed is not None:
                            parsed = ExtractedResponse.model_validate(response.parsed)
                        else:
                            response_text = response.text or ""
                            json_text = _extract_json_text(response_text)
                            parsed = ExtractedResponse.model_validate(json.loads(json_text))
                        used_model = current_model
                        break
                    except Exception as exc:  # noqa: BLE001
                        last_exc = exc
                        err_text_local = str(exc)
                        wait_seconds = _extract_retry_seconds(err_text_local)
                        if _is_quota_error(err_text_local) and wait_seconds is not None:
                            if wait_seconds <= MAX_WAIT_RETRY_SECONDS:
                                time.sleep(wait_seconds + 0.3)

                if parsed is not None:
                    break

                err_text = str(last_exc) if last_exc else "Unknown key error"
                key_attempt_errors.append(
                    f"model#{model_idx}({current_model}) key#{key_idx}: {_compact_error(err_text)}"
                )

                # If it's not key/quota related, fail fast for this document.
                if not _is_key_or_quota_error(err_text):
                    break

            if parsed is not None:
                break

        if parsed is None:
            error_text = " | ".join(key_attempt_errors) if key_attempt_errors else "Unknown error"
            retry_seconds = _extract_retry_seconds(error_text)
            if retry_seconds is not None and _is_quota_error(error_text):
                local_warnings.append(
                    f"Failed extraction for {filename}: quota/rate limit hit. Retry after ~{retry_seconds}s "
                    f"or switch model to gemini-2.5-flash-lite."
                )
            else:
                local_warnings.append(f"Failed extraction for {filename}: {error_text}")
            return local_rows, local_warnings

        if not parsed.records:
            local_warnings.append(f"No brand records returned for {filename}.")
            return local_rows, local_warnings

        for record in parsed.records:
            local_rows.append(_record_to_row(filename, record))

        if used_model != model_name:
            local_warnings.append(
                f"{filename}: fallback model used ({used_model}) due limits/issues on {model_name}."
            )

        return local_rows, local_warnings

    if len(documents) <= 1:
        for filename, payload in documents:
            rows, warns = _process_one(filename, payload)
            all_rows.extend(rows)
            warnings.extend(warns)
    else:
        max_workers = min(MAX_PARALLEL_DOC_WORKERS, len(documents))
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(_process_one, filename, payload) for filename, payload in documents]
            for future in as_completed(futures):
                try:
                    rows, warns = future.result()
                    all_rows.extend(rows)
                    warnings.extend(warns)
                except Exception as exc:  # noqa: BLE001
                    warnings.append(f"Parallel extraction worker failed: {exc}")

    grouped: dict[tuple[str, str], dict] = {}
    for row in all_rows:
        key = (str(row["Filename"]), str(row["Brand"]))
        if key not in grouped:
            grouped[key] = row
            continue

        existing = grouped[key]
        current_steps = str(row.get("Step Therapy Requirements Documented in Policy", ""))
        existing_steps = str(existing.get("Step Therapy Requirements Documented in Policy", ""))
        if len(current_steps) > len(existing_steps):
            grouped[key] = row

    deduped = list(grouped.values())
    deduped.sort(key=lambda r: (str(r["Filename"]).lower(), str(r["Brand"]).lower()))
    return deduped, warnings


def build_template_hints(template_rows: list[dict[str, str]]) -> dict[str, list[str]]:
    hints: dict[str, list[str]] = defaultdict(list)
    for row in template_rows:
        filename = str(row.get("Filename", "")).strip()
        brand = str(row.get("Brand", "")).strip()
        if filename and brand:
            hints[filename].append(brand)
    return hints
