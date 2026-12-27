"""Stateless retrieval across optional shared material and transient local candidates."""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from engine import ASSETS, COURSES, data, embed, search, VECTORS
import numpy as np
import re
from threading import Lock
from typing import Annotated

router = APIRouter()
lock = Lock()
shared = data("passages.json") if (ASSETS / "passages.json").exists() else []
matrix = np.load(ASSETS / "passages.npy", allow_pickle=False).astype(np.float32) if shared else None
lessons = {c["course"]: c["topics"] for c in COURSES}


class Request(BaseModel):
    query: str = Field(min_length=1, max_length=700)
    library: bool = False
    candidates: list[Annotated[str, Field(min_length=1, max_length=1200)]] = Field(default_factory=list, max_length=12)


def keywords(s):
    return set(re.findall(r"[\w-]{3,}", s.casefold())) - set(
        "the and this that explain please what how why does can about with are you for from give example work works mean means define simple terms concept".split())


@router.post("/api/notebook/retrieve")
def retrieve(q: Request):
    if not q.query.strip() or not (q.library or q.candidates):
        raise HTTPException(422, "Ask a question and select a source.")
    if not lock.acquire(timeout=5):
        raise HTTPException(503, "Please try again shortly")
    try:
        vector = embed(q.query)
        words = keywords(q.query)

        def score(value, text):
            return float(value) + 0.13 * len(words & keywords(text)) / max(1, len(words))

        def relevant(value, text):
            shared_terms = len(words & keywords(text))
            return value >= .71 or (value >= .42 and shared_terms >= min(2, max(1, len(words))))

        local = sorted([{"index": i, "score": score(embed(s) @ vector, s)}
                        for i, s in enumerate(q.candidates)], key=lambda x: -x["score"])
        results = []
        method = "semantic"
        if q.library:
            if shared:
                sims = matrix @ vector
                for i in np.argsort(-sims)[:20]:
                    row = shared[i]
                    value = score(sims[i], row["text"])
                    if relevant(value, row["text"]):
                        title = re.sub(r"\b[A-Z]{3}\d{3}\b|\(\)", "", row["name"]).strip(" ()")
                        results.append(dict(row, name=title or "Lecture notes", score=value))
            match = search(None, q.query[:280])
            i, code, method = match["index"], match["course"], match["method"]
            if i is not None:
                lesson = lessons[code][i]
                value = score(VECTORS[code][i] @ vector, lesson["topic"] + " " + lesson["lesson"])
                if relevant(value, lesson["topic"] + " " + lesson["lesson"]):
                    results.append(dict(name=lesson["topic"], text=lesson["lesson"][:1200],
                                        page=0, score=value+.08))
        return {"ranked": local, "library": sorted(results, key=lambda x: -x["score"])[:5], "method": method}
    finally:
        lock.release()
