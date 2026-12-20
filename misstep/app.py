"""Misstep web app: paste your working, find the first wrong step and why."""
from __future__ import annotations

from pathlib import Path

import io

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .diagnose import check_solution
from .practice import practice_like
from .malrules import BY_ID

app = FastAPI(title="Misstep")
STATIC = Path(__file__).resolve().parents[1] / "static"


class Work(BaseModel):
    lines: list[str]
    final_answer_check_factoring: bool = False


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.post("/api/check")
def check(work: Work):
    rep = check_solution(work.lines, final_factor=work.final_answer_check_factoring)
    out = {"lines": rep.lines, "first_wrong": rep.first_wrong, "diagnosis": rep.diagnosis,
           "parse_errors": rep.parse_errors, "practice": None}
    if rep.first_wrong is not None and rep.diagnosis and rep.diagnosis["matches"]:
        out["practice"] = practice_like(rep.lines[rep.first_wrong - 1])
    return out


class BatchItem(BaseModel):
    id: str
    lines: list[str]
    final_answer_check_factoring: bool = False


class Batch(BaseModel):
    items: list[BatchItem]


@app.post("/api/check_batch")
def check_batch(batch: Batch):
    """For homework platforms: check many students' typed working in one call."""
    out = []
    for it in batch.items[:500]:
        rep = check_solution(it.lines, final_factor=it.final_answer_check_factoring)
        top = (rep.diagnosis or {}).get("matches") or []
        out.append({"id": it.id, "first_wrong_line": rep.first_wrong,
                    "misconception": top[0]["rule_id"] if top else None,
                    "name": top[0]["name"] if top else None,
                    "unreadable_lines": sorted(rep.parse_errors)})
    return {"results": out}


@app.post("/api/read_image")
async def read_image(file: UploadFile = File(...)):
    """Experimental: handwritten working (photo) -> lines of text, then checked."""
    try:
        from PIL import Image
        from .handwriting import read_working
    except Exception as e:  # torch or the model file not installed
        return {"error": f"Handwriting reading is not installed: {e}"}
    img = Image.open(io.BytesIO(await file.read()))
    lines = read_working(img)
    return {"lines": lines}


@app.get("/api/misconceptions")
def misconceptions():
    return [{"id": r.id, "name": r.name, "wrong": r.wrong, "right": r.right} for r in BY_ID.values()]
