"""
RAG Engine: chunking, embedding, storing, and retrieving document chunks.
"""
import re
from typing import List, Dict, Any, Optional
from services.embedder import embed_texts, embed_query
from services.supabase_client import get_supabase_admin


def chunk_pages(pages: List[Dict], chunk_size: int = 500, overlap: int = 50) -> List[Dict]:
    """
    Split page texts into overlapping chunks.
    Each chunk retains the source page number.
    """
    chunks = []
    for page_data in pages:
        text = page_data["text"]
        page_num = page_data["page"]

        words = text.split()
        if len(words) <= chunk_size:
            chunks.append({
                "text": text,
                "page": page_num,
                "chunk_index": len(chunks)
            })
        else:
            start = 0
            while start < len(words):
                end = min(start + chunk_size, len(words))
                chunk_text = " ".join(words[start:end])
                chunks.append({
                    "text": chunk_text,
                    "page": page_num,
                    "chunk_index": len(chunks)
                })
                if end >= len(words):
                    break
                start += chunk_size - overlap

    return chunks


def store_chunks(document_id: str, user_id: str, chunks: List[Dict]) -> int:
    """Embed and store chunks in Supabase pgvector. Returns count stored."""
    supabase = get_supabase_admin()

    texts = [c["text"] for c in chunks]
    embeddings = embed_texts(texts)

    records = []
    for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
        records.append({
            "document_id": document_id,
            "user_id": user_id,
            "content": chunk["text"],
            "page_number": chunk["page"],
            "chunk_index": chunk["chunk_index"],
            "embedding": embedding,
        })

    # Insert in batches of 50
    batch_size = 50
    for i in range(0, len(records), batch_size):
        batch = records[i:i + batch_size]
        supabase.table("document_chunks").insert(batch).execute()

    return len(records)


def retrieve_chunks(
    query: str,
    document_ids: List[str],
    match_count: int = 5
) -> List[Dict]:
    """
    Retrieve top-k relevant chunks from Supabase using vector similarity.
    """
    supabase = get_supabase_admin()
    query_embedding = embed_query(query)

    try:
        result = supabase.rpc(
            "match_chunks",
            {
                "query_embedding": query_embedding,
                "doc_ids": document_ids,
                "match_count": match_count,
            }
        ).execute()
        return result.data or []
    except Exception as e:
        print("RPC ERROR match_chunks:", e)
        return []


def format_context_with_pages(chunks: List[Dict]) -> str:
    """Format retrieved chunks into a context string with page citations."""
    if not chunks:
        return "No relevant content found."

    context_parts = []
    for chunk in chunks:
        page_ref = f"[Page {chunk['page_number']}]" if chunk.get("page_number") else ""
        context_parts.append(f"{page_ref} {chunk['content']}")

    return "\n\n".join(context_parts)
