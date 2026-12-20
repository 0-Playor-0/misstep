"""Misstep web app: paste your working, find the first wrong step and why."""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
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


@app.get("/api/misconceptions")
def misconceptions():
    return [{"id": r.id, "name": r.name, "wrong": r.wrong, "right": r.right} for r in BY_ID.values()]
