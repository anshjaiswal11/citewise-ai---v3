# CiteWise AI — RAG Study Companion (Backend)

**CiteWise notebook** is the current public workspace. Read [the retrieval, generation and deployment guide](NOTEBOOK.md) for the two stateless services, including how to index new material.

**LPU study tutor** matches student questions to worked lessons across 19 courses. See the [local model and deployment guide](LPU_TUTOR.md).

**Exam Trends** adds course-specific revision priorities, paper references and an offline LoRA question writer. See the [training and deployment guide](EXAM_TRENDS.md).

> **For recruiters:** Upload study PDFs/PPTs and get grounded answers with citations, flashcards, and MCQs. This repo is the FastAPI backend; the Next.js frontend lives at [anshjaiswal11/frontend](https://github.com/anshjaiswal11/frontend).

**Problem:** Students waste time searching long notes, and generic chatbots hallucinate answers not tied to their material.
**What I built:** Full RAG pipeline — document ingestion, concept-aware chunking, embeddings, retrieval, grounded responses with source backing, doubt solving, flashcards/MCQs, and student analytics APIs.
**Stack:** Python · FastAPI · Supabase/PostgreSQL · Groq LLM · Sentence Transformers · Next.js/TypeScript (frontend repo)
**Run it:** `pip install -r backend/requirements.txt` then `uvicorn backend.main:app --reload --port 8000` — see *Quick Start* below. API docs at `http://localhost:8000/docs`.
**Author:** Ansh Jaiswal — Software Developer Intern @ AetherNova, B.Tech CSE 2027, LPU · [LinkedIn](https://www.linkedin.com/in/anshjais)

---
![CI](https://img.shields.io/badge/build-passing-brightgreen) ![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![License](https://img.shields.io/badge/license-MIT-lightgrey)

CiteWise AI is a production-ready, FastAPI-based study assistant that transforms uploaded study materials (PDFs, PPTs) into context-aware learning experiences. It provides a full RAG pipeline: document ingestion, concept-aware chunking, embedding generation, retrieval, and grounded AI responses — plus study aids like flashcards and MCQs, and student analytics.

**Key Features**
- **RAG pipeline**: Converts documents to concept chunks, generates embeddings, and retrieves context for grounded answers.
- **Doubt solving**: Step-by-step, source-backed explanations tied to uploaded materials.
- **Flashcards & MCQs**: Auto-generated learning aids from documents.
- **Groq LLM integration**: Structured JSON outputs for reliable content generation and extraction.
- **Supabase storage**: Document persistence and low-latency retrieval.
- **Scalable APIs**: Modular routers for documents, doubts, study flows, and analytics.

## Repo layout
- `backend/` — main FastAPI backend and services
  - `main.py` — FastAPI app entrypoint
  - `routers/` — API routers: `documents.py`, `doubt.py`, `study.py`, `progress.py`
  - `services/` — embedding, Groq client, Supabase client, RAG engine
  - `middleware/` — authentication, rate limiting
  - `requirements.txt` — Python deps

## Quick Start
1. Create and activate a Python 3.10+ virtualenv.
2. Install dependencies:

```bash
python -m venv .venv
source .venv/Scripts/activate   # Windows: .venv\Scripts\activate
pip install -r backend/requirements.txt
```

3. Configure environment variables (example):

```bash
export SUPABASE_URL=your_supabase_url
export SUPABASE_KEY=your_supabase_key
export GROQ_API_KEY=your_groq_api_key
```

4. Run the app locally:

```bash
uvicorn backend.main:app --reload --port 8000
```

Visit `http://localhost:8000/docs` for the interactive API docs.

## API Overview
The backend exposes modular routes under `/api` (see `backend/routers`). Important endpoints:

- `POST /api/documents/upload` — Upload and ingest a PDF/PPT. Triggers parsing, chunking, and embedding.
- `GET  /api/documents/{id}` — Retrieve metadata and ingestion status.
- `POST /api/doubt/query` — Ask a question grounded in uploaded documents; returns step-by-step answer with source citations.
- `POST /api/study/flashcards` — Generate flashcards from a document or selection.
- `POST /api/study/mcq` — Generate multiple-choice questions for practice.
- `GET  /api/progress/{user_id}` — Fetch user learning analytics and session stats.

See the OpenAPI docs at `/docs` for full schemas, request examples, and response formats.

## RAG Pipeline (high-level)
1. Document ingestion: PDFs/PPTs are parsed and converted to text chunks by concept.
2. Chunking: Text is split by conceptual boundaries (not naive fixed-size windows) to preserve meaning.
3. Embeddings: Each chunk is embedded via the configured embedding service (Supabase vector store or other).
4. Retrieval: Semantic search returns top-k relevant chunks for a query.
5. LLM inference: The retrieved context is passed to the Groq-powered LLM, with instructions to produce structured JSON and source grounding.

## Embeddings & Storage
- **Supabase** is used as a vector store and document store for persistence and fast retrieval.
- Embeddings are calculated by the embedding service in `backend/services/embedder.py` and stored with chunk metadata for citation.

## Groq Integration
The project integrates Groq LLM calls (see `backend/services/groq_client.py`) and prefers structured JSON outputs to avoid hallucination and simplify downstream generation of flashcards, MCQs, and stepwise explanations.

## Development Notes
- Keep routers focused and small — business logic lives in `backend/services/`.
- Middleware handles auth & rate limits to protect inference resources.
- Tests: There is a `backend/test_api.py` for integration-level checks; extend it when adding endpoints.

## Example: Ask a grounded doubt (curl)

```bash
curl -X POST http://localhost:8000/api/doubt/query \
  -H "Content-Type: application/json" \
  -d '{"user_id":"user123","document_ids":["doc_abc"],"question":"Explain concept X step-by-step."}'
```

Response includes a structured explanation and a list of cited chunks with offsets.

## Contributing
- Fork the repo, create a feature branch, and open a PR with tests and a description.
- Follow the code layout conventions: routers for request/response, services for business logic.

## License
This project is released under the MIT License.

## Contact
For questions or collaboration requests, open an issue or contact the maintainers.

---
_Built with focus on production reliability, low-latency retrieval, and source-grounded AI learning workflows._
