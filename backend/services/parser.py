"""
Document parser service.
Extracts text with page/slide metadata from PDF, PPTX, DOCX files.
"""
import io
from typing import List, Dict, Any
import fitz  # PyMuPDF
from pptx import Presentation
from docx import Document


def parse_pdf(file_bytes: bytes) -> List[Dict[str, Any]]:
    """Extract text per page from PDF bytes."""
    pages = []
    doc = fitz.open(stream=file_bytes, filetype="pdf")
    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text("text").strip()
        if text:
            pages.append({
                "page": page_num + 1,
                "text": text,
                "char_count": len(text)
            })
    doc.close()
    return pages


def parse_pptx(file_bytes: bytes) -> List[Dict[str, Any]]:
    """Extract text per slide from PPTX bytes."""
    pages = []
    prs = Presentation(io.BytesIO(file_bytes))
    for slide_num, slide in enumerate(prs.slides, 1):
        texts = []
        for shape in slide.shapes:
            if hasattr(shape, "text") and shape.text.strip():
                texts.append(shape.text.strip())
        text = "\n".join(texts)
        if text:
            pages.append({
                "page": slide_num,
                "text": text,
                "char_count": len(text)
            })
    return pages


def parse_docx(file_bytes: bytes) -> List[Dict[str, Any]]:
    """Extract text per paragraph group from DOCX bytes (groups of 5 paragraphs = 1 'page')."""
    doc = Document(io.BytesIO(file_bytes))
    paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]

    pages = []
    group_size = 10
    for i in range(0, len(paragraphs), group_size):
        group = paragraphs[i:i + group_size]
        text = "\n".join(group)
        pages.append({
            "page": (i // group_size) + 1,
            "text": text,
            "char_count": len(text)
        })
    return pages


def parse_document(file_bytes: bytes, filename: str) -> Dict[str, Any]:
    """Main entry point: parse file by extension and return structured data."""
    ext = filename.lower().split(".")[-1]

    if ext == "pdf":
        pages = parse_pdf(file_bytes)
        file_type = "pdf"
    elif ext in ("pptx", "ppt"):
        pages = parse_pptx(file_bytes)
        file_type = "pptx"
    elif ext in ("docx", "doc"):
        pages = parse_docx(file_bytes)
        file_type = "docx"
    else:
        raise ValueError(f"Unsupported file type: {ext}")

    total_text = "\n".join(p["text"] for p in pages)

    return {
        "pages": pages,
        "page_count": len(pages),
        "file_type": file_type,
        "total_chars": len(total_text),
    }
