"""
Groq API client wrapper.
Supports both regular and streaming completions.
Models: llama3-70b-8192 (reasoning), mixtral-8x7b-32768 (speed)
"""
from groq import Groq, AsyncGroq
from config import get_settings
from typing import AsyncGenerator, List, Dict

settings = get_settings()

# Sync client
_client = None
_async_client = None


def get_client() -> Groq:
    global _client
    if _client is None:
        _client = Groq(api_key=settings.groq_api_key)
    return _client


def get_async_client() -> AsyncGroq:
    global _async_client
    if _async_client is None:
        _async_client = AsyncGroq(api_key=settings.groq_api_key)
    return _async_client


def complete(
    messages: List[Dict],
    model: str = "llama-3.3-70b-versatile",
    max_tokens: int = 4096,
    temperature: float = 0.7,
) -> str:
    """Synchronous completion."""
    client = get_client()
    response = client.chat.completions.create(
        messages=messages,
        model=model,
        max_tokens=max_tokens,
        temperature=temperature,
    )
    return response.choices[0].message.content


async def stream_complete(
    messages: List[Dict],
    model: str = "llama-3.3-70b-versatile",
    max_tokens: int = 2048,
    temperature: float = 0.7,
) -> AsyncGenerator[str, None]:
    """Async streaming completion — yields text chunks."""
    client = get_async_client()
    stream = await client.chat.completions.create(
        messages=messages,
        model=model,
        max_tokens=max_tokens,
        temperature=temperature,
        stream=True,
    )
    async for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            yield delta
