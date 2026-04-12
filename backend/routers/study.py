"""
Study router: summary, flashcards, mindmap, MCQ, theory.
All powered by RAG + Groq.
"""
import json
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel
from typing import List, Optional

from middleware.auth import get_current_user
from middleware.rate_limit import limiter
from services.rag_engine import retrieve_chunks, format_context_with_pages
from services.groq_client import complete

router = APIRouter(prefix="/api/study", tags=["study"])


class StudyRequest(BaseModel):
    document_ids: List[str]
    topic: Optional[str] = None  # optional focus topic


class MCQRequest(BaseModel):
    document_ids: List[str]
    count: int = 10
    difficulty: str = "medium"  # easy, medium, hard


# ─────────────────────────────────────────────
# SUMMARY
# ─────────────────────────────────────────────
@router.post("/summary")
@limiter.limit("10/minute")
async def generate_summary(
    request: Request,
    body: StudyRequest,
    user_id: str = Depends(get_current_user)
):
    topic = body.topic or "the entire document"
    chunks = retrieve_chunks(topic, body.document_ids, match_count=8)
    context = format_context_with_pages(chunks)

    prompt = f"""You are an expert AI study assistant. Based on the following excerpts from a student's study material, create a comprehensive yet concise summary.

DOCUMENT EXCERPTS:
{context}

Create a well-structured summary with:
1. **Key Concepts** (bullet points, with page references like [Page X])
2. **Main Ideas** (3–5 paragraphs)
3. **Important Terms** (brief definitions)
4. **Quick Review** (5 key takeaways)

Always cite page numbers like [Page X] when referencing specific content.
Format using markdown."""

    result = complete(
        messages=[{"role": "user", "content": prompt}],
        model="llama-3.3-70b-versatile",
        max_tokens=3000
    )
    return {"summary": result, "pages_referenced": list(set(c.get("page_number") for c in chunks))}


# ─────────────────────────────────────────────
# FLASHCARDS
# ─────────────────────────────────────────────
@router.post("/flashcards")
@limiter.limit("10/minute")
async def generate_flashcards(
    request: Request,
    body: StudyRequest,
    user_id: str = Depends(get_current_user)
):
    topic = body.topic or "all key concepts"
    chunks = retrieve_chunks(topic, body.document_ids, match_count=10)
    context = format_context_with_pages(chunks)

    prompt = f"""You are a study flashcard generator. Based on the document excerpts, create 15 high-quality flashcards.

DOCUMENT EXCERPTS:
{context}

Return ONLY a JSON array (no other text) in this exact format:
[
  {{
    "id": 1,
    "question": "What is...",
    "answer": "...",
    "page": 3,
    "difficulty": "medium",
    "topic": "topic name"
  }}
]

Include the page number where the concept is found. Mix easy, medium, and hard cards."""

    result = complete(
        messages=[{"role": "user", "content": prompt}],
        model="llama-3.3-70b-versatile",
        max_tokens=3000,
        temperature=0.5
    )

    # Extract JSON from response
    try:
        start = result.find("[")
        end = result.rfind("]") + 1
        flashcards = json.loads(result[start:end])
    except:
        flashcards = []

    return {"flashcards": flashcards}


# ─────────────────────────────────────────────
# MIND MAP
# ─────────────────────────────────────────────
@router.post("/mindmap")
@limiter.limit("10/minute")
async def generate_mindmap(
    request: Request,
    body: StudyRequest,
    user_id: str = Depends(get_current_user)
):
    chunks = retrieve_chunks("main topics concepts", body.document_ids, match_count=12)
    context = format_context_with_pages(chunks)

    prompt = f"""You are an expert at creating mind maps. Based on the document excerpts, create a hierarchical mind map structure.

DOCUMENT EXCERPTS:
{context}

Return ONLY a JSON object (no other text) in this exact D3-compatible format:
{{
  "name": "Main Topic",
  "children": [
    {{
      "name": "Subtopic 1",
      "page": 1,
      "children": [
        {{"name": "Concept A", "page": 2, "children": []}},
        {{"name": "Concept B", "page": 3, "children": []}}
      ]
    }},
    {{
      "name": "Subtopic 2",
      "page": 4,
      "children": [
        {{"name": "Concept C", "page": 5, "children": []}}
      ]
    }}
  ]
}}

Make it comprehensive with 4–6 main branches, each with 3–5 sub-concepts. Include page numbers."""

    result = complete(
        messages=[{"role": "user", "content": prompt}],
        model="llama-3.3-70b-versatile",
        max_tokens=2000,
        temperature=0.3
    )

    try:
        start = result.find("{")
        end = result.rfind("}") + 1
        mindmap = json.loads(result[start:end])
    except:
        mindmap = {"name": "Topic", "children": []}

    return {"mindmap": mindmap}


# ─────────────────────────────────────────────
# MCQ TEST
# ─────────────────────────────────────────────
@router.post("/mcq")
@limiter.limit("5/minute")
async def generate_mcq(
    request: Request,
    body: MCQRequest,
    user_id: str = Depends(get_current_user)
):
    chunks = retrieve_chunks("important concepts questions", body.document_ids, match_count=12)
    context = format_context_with_pages(chunks)

    prompt = f"""You are an expert exam question creator. Create {body.count} multiple choice questions at {body.difficulty} difficulty.

DOCUMENT EXCERPTS:
{context}

Return ONLY a JSON array (no other text):
[
  {{
    "id": 1,
    "question": "What does X mean?",
    "options": ["A) ...", "B) ...", "C) ...", "D) ..."],
    "correct": "A",
    "explanation": "Because...",
    "page": 3,
    "topic": "topic name",
    "difficulty": "{body.difficulty}"
  }}
]

Make questions test deep understanding, not just memorization. Always include the correct answer and a clear explanation."""

    result = complete(
        messages=[{"role": "user", "content": prompt}],
        model="llama-3.3-70b-versatile",
        max_tokens=4096,
        temperature=0.4
    )

    try:
        start = result.find("[")
        end = result.rfind("]") + 1
        mcqs = json.loads(result[start:end])
    except:
        mcqs = []

    return {"questions": mcqs}


# ─────────────────────────────────────────────
# THEORY Q&A
# ─────────────────────────────────────────────
@router.post("/theory")
@limiter.limit("5/minute")
async def generate_theory(
    request: Request,
    body: StudyRequest,
    user_id: str = Depends(get_current_user)
):
    topic = body.topic or "key concepts"
    chunks = retrieve_chunks(topic, body.document_ids, match_count=10)
    context = format_context_with_pages(chunks)

    prompt = f"""Create 8 long-answer theory questions with model answers for exam preparation.

DOCUMENT EXCERPTS:
{context}

Return ONLY a JSON array:
[
  {{
    "id": 1,
    "question": "Explain in detail...",
    "model_answer": "A comprehensive answer...",
    "key_points": ["Point 1", "Point 2", "Point 3"],
    "marks": 10,
    "page": 5,
    "topic": "topic name"
  }}
]

Make questions open-ended, requiring 150–300 word answers. Include key points that earn marks."""

    result = complete(
        messages=[{"role": "user", "content": prompt}],
        model="llama-3.3-70b-versatile",
        max_tokens=4096,
        temperature=0.5
    )

    try:
        start = result.find("[")
        end = result.rfind("]") + 1
        questions = json.loads(result[start:end])
    except:
        questions = []

    return {"questions": questions}
