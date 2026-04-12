"""
Progress router: save test results and get AI tutor feedback.
"""
import json
from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel
from typing import List, Dict, Any, Optional

from middleware.auth import get_current_user
from middleware.rate_limit import limiter
from services.supabase_client import get_supabase_admin
from services.groq_client import complete

router = APIRouter(prefix="/api/progress", tags=["progress"])


class SaveTestRequest(BaseModel):
    document_ids: List[str]
    test_type: str  # 'mcq' | 'theory'
    score: int
    total: int
    results: List[Dict[str, Any]]  # [{questionId, topic, correct, explanation}]


@router.post("/save")
@limiter.limit("20/minute")
async def save_test_result(
    request: Request,
    body: SaveTestRequest,
    user_id: str = Depends(get_current_user)
):
    """Save test results and generate AI tutor feedback on weak areas."""
    supabase = get_supabase_admin()

    # Determine weak and strong topics
    wrong = [r for r in body.results if not r.get("correct")]
    correct = [r for r in body.results if r.get("correct")]
    weak_topics = list(set(r.get("topic", "General") for r in wrong))
    strong_topics = list(set(r.get("topic", "General") for r in correct))

    # Generate AI tutor feedback
    feedback_prompt = f"""A student just completed a {body.test_type.upper()} test.
Score: {body.score}/{body.total} ({round(body.score/body.total*100)}%)
Weak topics: {', '.join(weak_topics) if weak_topics else 'None'}
Strong topics: {', '.join(strong_topics) if strong_topics else 'None'}

Write a brief, encouraging tutor feedback message (3–4 sentences) that:
1. Acknowledges their score positively
2. Points out which topics need more attention
3. Gives a specific study suggestion
4. Ends with motivation

Keep it concise and friendly."""

    ai_feedback = complete(
        messages=[{"role": "user", "content": feedback_prompt}],
        model="llama-3.3-70b-versatile",
        max_tokens=300,
        temperature=0.7
    )

    # Save test session
    session_data = {
        "user_id": user_id,
        "document_ids": body.document_ids,
        "test_type": body.test_type,
        "score": body.score,
        "total": body.total,
        "results": body.results,
    }
    supabase.table("test_sessions").insert(session_data).execute()

    # Upsert progress for each document
    for doc_id in body.document_ids:
        supabase.table("progress").upsert({
            "user_id": user_id,
            "document_id": doc_id,
            "weak_topics": weak_topics,
            "strong_topics": strong_topics,
            "ai_feedback": ai_feedback,
        }, on_conflict="user_id,document_id").execute()

    return {
        "weak_topics": weak_topics,
        "strong_topics": strong_topics,
        "ai_feedback": ai_feedback,
        "percentage": round(body.score / body.total * 100) if body.total > 0 else 0
    }


@router.get("/tutor")
async def get_tutor_feedback(user_id: str = Depends(get_current_user)):
    """Get the AI tutor's overall analysis of the user's learning."""
    supabase = get_supabase_admin()

    # Get all progress records
    progress = supabase.table("progress").select("*").eq("user_id", user_id).execute()
    sessions = supabase.table("test_sessions").select("*").eq("user_id", user_id).order("created_at", desc=True).limit(10).execute()

    all_weak = []
    for p in (progress.data or []):
        all_weak.extend(p.get("weak_topics") or [])

    top_weak = list(set(all_weak))[:5]
    total_tests = len(sessions.data or [])
    avg_score = 0
    if sessions.data:
        scores = [s["score"] / s["total"] * 100 for s in sessions.data if s.get("total")]
        avg_score = round(sum(scores) / len(scores)) if scores else 0

    return {
        "total_tests": total_tests,
        "average_score": avg_score,
        "top_weak_topics": top_weak,
        "recent_sessions": sessions.data[:5] if sessions.data else [],
        "progress_records": progress.data or [],
    }


@router.get("/stats")
async def get_stats(user_id: str = Depends(get_current_user)):
    """Dashboard stats for the current user."""
    supabase = get_supabase_admin()

    docs = supabase.table("documents").select("id", count="exact").eq("user_id", user_id).execute()
    sessions = supabase.table("test_sessions").select("score,total").eq("user_id", user_id).execute()

    total_docs = docs.count or 0
    total_tests = len(sessions.data or [])
    avg_score = 0
    if sessions.data:
        scores = [s["score"] / s["total"] * 100 for s in sessions.data if s.get("total")]
        avg_score = round(sum(scores) / len(scores)) if scores else 0

    return {
        "total_documents": total_docs,
        "total_tests": total_tests,
        "average_score": avg_score,
    }
