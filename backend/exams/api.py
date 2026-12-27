"""Public revision catalogues and optional local study question routing."""
import json
import os
from functools import lru_cache
from pathlib import Path
from threading import Lock

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

router = APIRouter(prefix="/api/exams", tags=["exam trends"])
courses = json.loads(Path(__file__).with_name("lessons.json").read_text(encoding="utf8"))
topics = {c["course"]: [t["topic"] for t in c["topics"]] for c in courses}
model_dir = os.getenv("CITEWISE_TUTOR_DIR")
model_lock = Lock()


@router.get("/lessons")
def lessons():
    return {"courses": courses, "search": bool(model_dir)}


@lru_cache(maxsize=1)
def local_index():
    from exams.lesson_index import LessonIndex
    return LessonIndex(Path(model_dir))


class StudyQuery(BaseModel):
    course: str = Field(max_length=16)
    query: str = Field(min_length=2, max_length=280)


@router.post("/match")
def match(body: StudyQuery):
    if body.course not in topics:
        raise HTTPException(404, "Unknown course")
    if not model_dir:
        raise HTTPException(503, "Local model disabled")
    query = " ".join(body.query.split())
    if len(query) < 2:
        raise HTTPException(422, "Enter a question")
    if not model_lock.acquire(timeout=2):
        raise HTTPException(503, "Tutor busy")
    try:
        index = local_index().search(body.course, topics[body.course], query)
        return {"index": index}
    finally:
        model_lock.release()


@router.get("/catalogue", response_class=FileResponse)
def catalogue():
    return FileResponse(Path(__file__).with_name("catalogue.json"),
                        media_type="application/json",
                        headers={"Cache-Control": "public, max-age=60"})
