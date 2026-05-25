from __future__ import annotations

import uuid
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from .constants import SUBMISSION_COLUMNS
from .extractor import build_template_hints, extract_rows_from_documents
from .key_utils import resolve_api_keys
from .utils import align_to_template, build_output_frame, flatten_pdf_uploads, load_template_pairs

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="PA Policy Intelligence")
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


@app.get("/")
def home(request: Request):
    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "default_model": "gemini-2.5-flash",
        },
    )


@app.post("/api/process")
async def process_documents(
    files: Annotated[list[UploadFile], File(...)],
    api_key: Annotated[str | None, Form()] = None,
    llm_name: Annotated[str, Form(alias="model_name")] = "gemini-2.5-flash",
    template_file: Annotated[UploadFile | None, File()] = None,
):
    api_keys = resolve_api_keys(BASE_DIR, api_key)
    if not api_keys:
        raise HTTPException(
            status_code=400,
            detail=(
                "No Gemini API key available. Add one in gemini_keys.txt, "
                "set GEMINI_API_KEY / GEMINI_API_KEYS, or pass api_key in request."
            ),
        )

    if not files:
        raise HTTPException(status_code=400, detail="Upload at least one PDF or ZIP file.")

    raw_files: list[tuple[str, bytes]] = []
    for upload in files:
        if not upload.filename:
            continue
        raw_files.append((upload.filename, await upload.read()))

    documents, prep_warnings = flatten_pdf_uploads(raw_files)
    if not documents:
        raise HTTPException(status_code=400, detail="No PDF files found in upload.")

    template_pairs = None
    template_hints = None
    if template_file and template_file.filename:
        payload = await template_file.read()
        try:
            template_pairs = load_template_pairs(template_file.filename, payload)
            template_hints = build_template_hints(template_pairs.to_dict(orient="records"))
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=f"Template parse error: {exc}") from exc

    extracted_rows, extraction_warnings = extract_rows_from_documents(
        documents=documents,
        api_keys=api_keys,
        model_name=llm_name.strip(),
        template_hints=template_hints,
    )

    extracted_df = build_output_frame(extracted_rows)

    if template_pairs is not None:
        final_df = align_to_template(template_pairs, extracted_df)
    else:
        final_df = extracted_df

    for col in SUBMISSION_COLUMNS:
        if col not in final_df.columns:
            final_df[col] = "NA"
    final_df = final_df[SUBMISSION_COLUMNS]

    job_id = uuid.uuid4().hex[:10]
    job_dir = OUTPUT_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    csv_path = job_dir / "result.csv"
    final_df.to_csv(csv_path, index=False)

    preview_rows = final_df.head(40).to_dict(orient="records")
    return JSONResponse(
        {
            "job_id": job_id,
            "saved_csv": str(csv_path),
            "download_url": f"/api/download/{job_id}",
            "row_count": int(len(final_df)),
            "processed_pdf_count": len(documents),
            "warnings": prep_warnings + extraction_warnings,
            "preview_rows": preview_rows,
            "columns": SUBMISSION_COLUMNS,
        }
    )


@app.get("/api/download/{job_id}")
def download_csv(job_id: str):
    csv_path = OUTPUT_DIR / job_id / "result.csv"
    if not csv_path.exists():
        raise HTTPException(status_code=404, detail="Result not found")
    return FileResponse(
        path=str(csv_path),
        filename="result.csv",
        media_type="text/csv",
    )
