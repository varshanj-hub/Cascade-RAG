"""CASCADE FastAPI application.

Exposes the LangGraph RAG agent over HTTP.

Run (development):
    uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

Run (Docker):
    docker-compose up --build
"""

import logging
import os
import sys
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# Ensure project root is on sys.path when running from within api/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from api.schemas import HealthResponse, QueryRequest, QueryResponse

logging.basicConfig(level=getattr(logging, config.LOG_LEVEL, logging.INFO))
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Warm up Qdrant connection and embedding model at startup."""
    logger.info("CASCADE API starting up...")
    try:
        # Importing tools triggers fastembed model init (downloads if not cached)
        from agent.tools import _get_client, embedder  # noqa: F401

        client = _get_client()
        count = client.count(collection_name=config.COLLECTION_NAME).count
        logger.info(f"Qdrant connected — {count:,} vectors in '{config.COLLECTION_NAME}'")
        logger.info(f"Embedding model loaded: {config.EMBEDDING_MODEL}")

        # Pre-compile the graph so first request is not slow
        from agent.graph import cascade_graph  # noqa: F401

        logger.info("LangGraph compiled and ready")
    except Exception as exc:
        logger.warning(f"Startup check failed (API will still serve requests): {exc}")

    yield

    logger.info("CASCADE API shutting down...")


app = FastAPI(
    title="CASCADE",
    description="Autonomous microservice blast-radius and root-cause localizer",
    version=config.API_VERSION,
    lifespan=lifespan,
)

# CORS — allow all origins for demo
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Request logging middleware
@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.time()
    response = await call_next(request)
    elapsed_ms = (time.time() - start) * 1000
    logger.info(
        f"{request.method} {request.url.path} → {response.status_code} ({elapsed_ms:.1f}ms)"
    )
    return response


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/")
def root():
    return {
        "project": "CASCADE",
        "description": "Autonomous microservice blast-radius and root-cause localizer",
        "version": config.API_VERSION,
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", response_model=HealthResponse)
def health():
    """Check Qdrant connectivity, embedding model, and API key — never raises."""
    qdrant_connected = False
    qdrant_vector_count = 0
    embedding_model_loaded = False

    try:
        from agent.tools import _get_client, embedder

        client = _get_client()
        qdrant_vector_count = client.count(collection_name=config.COLLECTION_NAME).count
        qdrant_connected = True
        embedding_model_loaded = embedder is not None
    except Exception:
        pass

    groq_api_key_set = bool(config.GROQ_API_KEY)

    if qdrant_connected and embedding_model_loaded and groq_api_key_set:
        status = "healthy"
    elif groq_api_key_set and (qdrant_connected or embedding_model_loaded):
        status = "degraded"
    else:
        status = "unhealthy"

    return HealthResponse(
        status=status,
        qdrant_connected=qdrant_connected,
        qdrant_vector_count=qdrant_vector_count,
        embedding_model_loaded=embedding_model_loaded,
        groq_api_key_set=groq_api_key_set,
    )


@app.post("/query", response_model=QueryResponse)
def query_endpoint(request: QueryRequest):
    """Run a natural language query through the CASCADE RAG agent."""
    from agent.graph import invoke_graph

    total_start = time.time()

    try:
        result = invoke_graph(
            query=request.query,
            max_iterations=request.max_iterations,
            max_results=request.max_results,
        )
    except Exception as exc:
        error_msg = str(exc)

        if "429" in error_msg or "rate_limit" in error_msg.lower():
            return JSONResponse(
                status_code=503,
                content={"detail": "LLM rate limit exceeded — retry in a moment"},
            )

        if "timeout" in error_msg.lower() or "connection" in error_msg.lower():
            return JSONResponse(
                status_code=503,
                content={"detail": "Vector store unavailable"},
            )

        return JSONResponse(
            status_code=500,
            content={"detail": error_msg},
        )

    total_time_ms = (time.time() - total_start) * 1000

    # Extract top-3 non-header evidence lines from retrieved context
    context = result.get("retrieved_context", "")
    evidence = [
        line for line in context.splitlines() if line.strip() and not line.startswith("=")
    ][:3]

    return QueryResponse(
        query=request.query,
        intent=result.get("intent", ""),
        answer=result.get("answer", ""),
        evidence=evidence,
        critic_verdict=result.get("critic_verdict", ""),
        critic_reason=result.get("critic_reason", ""),
        iterations=result.get("iteration_count", 0),
        retrieval_time_ms=result.get("retrieval_time_ms", 0.0),
        generation_time_ms=result.get("generation_time_ms", 0.0),
        total_time_ms=total_time_ms,
    )
