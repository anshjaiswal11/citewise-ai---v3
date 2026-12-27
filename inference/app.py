"""Serve just the reviewed library and inference, independent of document storage."""
from notebook import router, lock
import re

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from engine import COURSES, NAMES, data, search, embed

app = FastAPI(title="CiteWise · study API", docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"])
catalogue = data("catalogue.json")
app.include_router(router)


@app.get("/")
@app.get("/health")
def health():
    return {"status": "ready", "courses": len(COURSES), "model": "SmolLM2-135M + LoRA / MiniLM"}


@app.get("/api/exams/catalogue")
def papers():
    return catalogue


@app.get("/api/exams/lessons")
def lessons():
    return {"courses": COURSES, "search": True, "globalSearch": True, "reflection": True}


class Query(BaseModel):
    course: str | None = Field(default=None, max_length=16)
    query: str = Field(min_length=2, max_length=280)


@app.post("/api/exams/match")
def match(body: Query):
    if body.course is not None and body.course not in NAMES:
        raise HTTPException(404, "Unknown course")
    q = " ".join(body.query.split())
    if len(q) < 2 or "<|" in q:
        raise HTTPException(422, "Please enter a study question")
    if not lock.acquire(timeout=4):
        raise HTTPException(503, "Please try again shortly")
    try:
        return search(body.course, q)
    finally:
        lock.release()


class Reflection(BaseModel):
    course: str = Field(max_length=16)
    index: int = Field(ge=0, le=2)
    explanation: str = Field(min_length=15, max_length=600)


@app.post("/api/exams/reflect")
def reflect(body: Reflection):
    if body.course not in NAMES:
        raise HTTPException(404, "Unknown course")
    text = " ".join(body.explanation.split())
    if len(text) < 15 or len(set(text.casefold().split())) < 3:
        raise HTTPException(422, "Write a sentence in your own words")
    group = next(c for c in COURSES if c["course"] == body.course)
    ref = group["topics"][body.index]
    concepts = re.split(r"(?<=[.!?])\s+(?=[A-Z])", ref["lesson"])
    if not lock.acquire(timeout=4):
        raise HTTPException(503, "Please try again shortly")
    try:
        vector = embed(text)
        related = [float(embed(sentence) @ vector) for sentence in concepts]
        # This measures thematic overlap only. Contradictory statements can be close.
        return {"ideas": [{"text": line, "similar": score >= 0.48}
                          for line, score in zip(concepts, related)],
                "practice": ref["question"]}
    finally:
        lock.release()
