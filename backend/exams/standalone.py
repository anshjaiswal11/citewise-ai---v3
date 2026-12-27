"""Lightweight deployment of just the public exam feature."""
import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from exams.api import router

app = FastAPI(title="CiteWise Exam Trends")
app.add_middleware(CORSMiddleware, allow_origins=[
    os.getenv("FRONTEND_URL", "http://localhost:3000").rstrip("/"),
    "http://localhost:3001", "http://127.0.0.1:3000", "http://127.0.0.1:3001"
], allow_methods=["GET", "POST"])
app.include_router(router)
