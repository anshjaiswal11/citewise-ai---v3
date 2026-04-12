"""
Doubt solver router: SSE streaming AI tutor.
"""
import json
from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import List

from middleware.auth import get_current_user
from middleware.rate_limit import limiter
from services.rag_engine import retrieve_chunks, format_context_with_pages
from services.groq_client import stream_complete

router = APIRouter(prefix="/api/doubt", tags=["doubt"])


class DoubtRequest(BaseModel):
    question: str
    document_ids: List[str]


@router.post("/ask")
@limiter.limit("20/minute")
async def ask_doubt(
    request: Request,
    body: DoubtRequest,
    user_id: str = Depends(get_current_user)
):
    chunks = retrieve_chunks(body.question, body.document_ids, match_count=8)
    context = format_context_with_pages(chunks)

    prompt = f"""You are a helpful, encouraging AI tutor helping a student understand a concept.
The student asked: "{body.question}"

Based on their document material:
{context}

Please explain the concept step-by-step. Use a friendly tone. Limit to 300 words."""

    async def generate():
        async for chunk in stream_complete(
            messages=[{"role": "user", "content": prompt}],
            model="llama-3.3-70b-versatile"
        ):
            yield f"data: {json.dumps({'token': chunk})}\n\n"
        yield f"data: {json.dumps({'done': True})}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")
