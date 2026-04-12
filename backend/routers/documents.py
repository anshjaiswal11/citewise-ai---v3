"""
Documents router: upload, list, delete.
Handles PDF, PPTX, DOCX parsing, embedding, and storage.
"""
import uuid
from fastapi import APIRouter, UploadFile, File, Depends, HTTPException, Request
from fastapi.responses import JSONResponse
from typing import List

from middleware.auth import get_current_user
from middleware.rate_limit import limiter
from services.parser import parse_document
from services.rag_engine import chunk_pages, store_chunks
from services.supabase_client import get_supabase_admin

router = APIRouter(prefix="/api/documents", tags=["documents"])

ALLOWED_TYPES = {"pdf", "pptx", "ppt", "docx", "doc"}
MAX_FILE_SIZE = 30 * 1024 * 1024  # 30MB


@router.post("/upload")
@limiter.limit("10/minute")
async def upload_document(
    request: Request,
    files: List[UploadFile] = File(...),
    user_id: str = Depends(get_current_user)
):
    """Upload one or more documents: parse → embed → store chunks."""
    results = []
    supabase = get_supabase_admin()

    for file in files:
        ext = file.filename.lower().split(".")[-1]
        if ext not in ALLOWED_TYPES:
            results.append({"filename": file.filename, "error": f"Unsupported type: {ext}"})
            continue

        file_bytes = await file.read()
        if len(file_bytes) > MAX_FILE_SIZE:
            results.append({"filename": file.filename, "error": "File too large (max 30MB)"})
            continue

        try:
            # Parse document
            parsed = parse_document(file_bytes, file.filename)

            # Upload to Supabase Storage
            storage_path = f"{user_id}/{uuid.uuid4()}/{file.filename}"
            supabase.storage.from_("study-docs").upload(
                path=storage_path,
                file=file_bytes,
                file_options={"content-type": file.content_type or "application/octet-stream"}
            )
            file_url = supabase.storage.from_("study-docs").get_public_url(storage_path)

            # Insert document record
            doc_id = str(uuid.uuid4())
            supabase.table("documents").insert({
                "id": doc_id,
                "user_id": user_id,
                "name": file.filename,
                "file_type": parsed["file_type"],
                "file_url": file_url,
                "page_count": parsed["page_count"],
                "status": "processing",
            }).execute()

            # Chunk + embed + store
            chunks = chunk_pages(parsed["pages"])
            chunk_count = store_chunks(doc_id, user_id, chunks)

            # Update status to ready
            supabase.table("documents").update({"status": "ready"}).eq("id", doc_id).execute()

            results.append({
                "document_id": doc_id,
                "filename": file.filename,
                "file_type": parsed["file_type"],
                "page_count": parsed["page_count"],
                "chunk_count": chunk_count,
                "status": "ready"
            })

        except Exception as e:
            results.append({"filename": file.filename, "error": str(e)})

    return JSONResponse(content={"results": results})


@router.get("/")
async def list_documents(user_id: str = Depends(get_current_user)):
    """List all documents for the current user."""
    supabase = get_supabase_admin()
    result = supabase.table("documents") \
        .select("*") \
        .eq("user_id", user_id) \
        .order("created_at", desc=True) \
        .execute()
    return {"documents": result.data}


@router.delete("/{document_id}")
async def delete_document(document_id: str, user_id: str = Depends(get_current_user)):
    """Delete a document and all its chunks."""
    supabase = get_supabase_admin()

    # Verify ownership
    doc = supabase.table("documents").select("id").eq("id", document_id).eq("user_id", user_id).execute()
    if not doc.data:
        raise HTTPException(status_code=404, detail="Document not found")

    # Delete chunks first (cascade should handle it, but explicit is safer)
    supabase.table("document_chunks").delete().eq("document_id", document_id).execute()
    supabase.table("documents").delete().eq("id", document_id).execute()

    return {"message": "Document deleted successfully"}
