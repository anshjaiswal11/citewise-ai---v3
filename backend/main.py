"""
Main FastAPI application entry point.
"""
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from contextlib import asynccontextmanager

from middleware.rate_limit import limiter
from routers import documents, study, doubt, progress
from config import get_settings

settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Preload embedding model on startup
    print("🚀 AI Study Companion API starting...")
    try:
        from services.embedder import get_model
        get_model()
        print("✅ Embedding model loaded")
    except Exception as e:
        print(f"⚠️ Model preload skipped: {e}")
    yield
    print("👋 Shutting down...")


app = FastAPI(
    title="AI Study Companion API",
    description="Intelligent study assistant powered by Groq LLaMA + RAG",
    version="1.0.0",
    lifespan=lifespan
)

# Rate limiting
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# CORS
# CORS
frontend_origin = settings.frontend_url.rstrip("/") if settings.frontend_url else None
allowed_origins = [o for o in [frontend_origin, "http://localhost:3000", "http://localhost:3001"] if o]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(documents.router)
app.include_router(study.router)
app.include_router(doubt.router)
app.include_router(progress.router)


@app.get("/")
async def root():
    return {
        "message": "AI Study Companion API",
        "status": "operational",
        "version": "1.0.0"
    }


@app.get("/health")
async def health():
    return {"status": "healthy"}
