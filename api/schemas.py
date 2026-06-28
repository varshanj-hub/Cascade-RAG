"""Pydantic request and response models for the CASCADE API."""

from pydantic import BaseModel


class QueryRequest(BaseModel):
    query: str
    max_results: int = 20
    max_iterations: int = 3


class QueryResponse(BaseModel):
    query: str
    intent: str
    answer: str
    evidence: list[str]
    critic_verdict: str
    critic_reason: str
    iterations: int
    retrieval_time_ms: float
    generation_time_ms: float
    total_time_ms: float


class HealthResponse(BaseModel):
    status: str
    qdrant_connected: bool
    qdrant_vector_count: int
    embedding_model_loaded: bool
    groq_api_key_set: bool
