from typing import List, Optional

from pydantic import BaseModel, Field


MAX_MESSAGE_CHARS = 4000


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)
    # Required: a shared default would put unrelated callers in one conversation.
    thread_id: str = Field(min_length=8, max_length=100)


class SourceChunk(BaseModel):
    source: str
    title: Optional[str] = None
    snippet: str
    relevance_score: Optional[float] = None


class ChatResponse(BaseModel):
    answer: str
    sources: List[SourceChunk] = []
    route: Optional[str] = None
    retries: int = 0


class IngestUrlRequest(BaseModel):
    url: str = Field(max_length=2000)
    crawl: bool = False
    max_pages: int = Field(default=5, ge=1, le=25)


class IngestResponse(BaseModel):
    status: str  # "ok" | "partial" | "error"
    chunks_added: int
    details: Optional[str] = None


class SourceInfo(BaseModel):
    source: str
    chunk_count: int


class HealthResponse(BaseModel):
    status: str
    gemini_model: str
    web_search_enabled: bool
    documents_ingested: bool
