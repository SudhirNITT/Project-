from __future__ import annotations


def build_extraction_prompt(filename: str, brand_hints: list[str] | None = None) -> str:
    hints = ""
    if brand_hints:
        joined = ", ".join(sorted(set(brand_hints)))
        hints = (
            f"\n\nPriority brand hints for this PDF: {joined}. "
            "If these brands appear, ensure they are extracted."
        )

    return f"""
You are an expert market-access policy analyst.

Task:
Extract structured data from this Prior Authorization (PA) policy PDF.
Return JSON only, with this exact shape:
{{
  "records": [
    {{
      "brand": "string",
      "age": "string",
      "step_therapy_requirements_documented_in_policy": "string",
      "number_of_steps_through_brands": "string",
      "number_of_steps_through_generic": "string",
      "step_through_phototherapy": "string",
      "tb_test_required": "string",
      "quantity_limits": "string",
      "specialist_types": "string",
      "initial_authorization_duration_in_months": "string",
      "reauthorization_duration_in_months": "string",
      "reauthorization_required": "string",
      "reauthorization_requirements_documented_in_policy": "string"
    }}
  ]
}}

Rules to follow:
1. Output one record per unique brand in this PDF.
2. Use values exactly from policy intent; if unavailable, output "NA".
3. For Age:
   - Keep explicit threshold when present (example: >=18).
   - If policy says FDA labeled age without numeric threshold, output "FDA labelled age".
4. Step Therapy Requirements Documented in Policy:
   - Include relevant step-therapy text for the brand.
   - If both universal and brand-specific criteria exist, include both.
   - If moderate-to-severe and severe are both present, prioritize moderate-to-severe.
5. Number of Steps through Brands / Generic:
   - Use count as string integer (example: "2").
   - Use "NA" when none required.
6. Step through-Phototherapy:
   - Output Yes/No/NA.
7. TB Test required:
   - Output Yes/No/NA.
8. Quantity Limits:
   - Capture only explicit quantity-limit statements, not dosage-only statements.
9. Reauthorization Required:
   - If reauthorization duration OR reauthorization requirements is non-NA, set to Yes.
   - Otherwise set No, unless policy context is missing (then NA).
10. Keep response strictly valid JSON without markdown fences.

Document filename: {filename}.{hints}
""".strip()
