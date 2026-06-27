# CASCADE — Autonomous Microservice Blast-Radius & Root-Cause Localizer

AIOps system that processes 13.3 million real RPC call records from Alibaba's
live microservice cluster, builds a 4.1-million-vector semantic index, and
exposes a self-correcting AI agent via REST API to answer two questions every
on-call SRE asks at 3AM:

> "What breaks if this service goes down?"
> "Which service caused this cascade failure?"

---

## Status

| Phase | What | Status |
|---|---|---|
| Phase 1 | PySpark ETL — 13.3M RPC records → 4.1M chunks | ✅ Complete |
| Phase 2 | RAG + LangGraph Agent — Agentic RAG + Self-RAG critic | ✅ Complete |
| Phase 3 | FastAPI REST API + Docker Compose | ✅ Complete |
| Phase 4 | RAGAS Evaluation — 1000-query benchmark | ⏳ In Progress |
| Phase 5 | LangSmith Observability | ⏳ Upcoming |
| Phase 6 | Redis Caching | ⏳ Upcoming |
| Phase 7 | Apache Airflow DAG Orchestration | ⏳ Upcoming |
| Phase 8 | Streamlit Demo UI | ⏳ Upcoming |

---

## Dataset

**Alibaba cluster-trace-microservices-v2022 (MSCallGraph)**
Source: https://github.com/alibaba/clusterdata/tree/master/cluster-trace-microservices-v2022

| Stage | Count |
|---|---|
| Raw records ingested | 13,332,356 |
| After cleaning + deduplication | 11,325,710 |
| After diversity sampling | 4,146,010 |
| Unique microservices | 17,636 |

---

## Architecture

```
Raw CSV (13.3M rows)
        ↓
PySpark ETL (etl.py)
  • Schema enforcement
  • Null filtering + deduplication
  • rpc_id parent-child parsing
  • Slow-call flagging (rt > 3× avg)
  • Stratified diversity sampling
  • Natural language chunk generation
        ↓
Parquet (4.1M chunks)
        ↓
Embedding — BAAI/bge-small-en-v1.5 (384-dim, CPU/ONNX)
        ↓
Qdrant Vector Store (4,146,010 vectors)
        ↓
LangGraph Agent
  • Intent Router → blast_radius | root_cause | anomaly_search | general
  • Qdrant semantic search + metadata filters
  • Self-RAG critic loop (max 3 iterations)
  • Groq LLM (llama-3.3-70b-versatile)
        ↓
FastAPI REST API
  POST /query → structured JSON answer
  GET  /health → system status
```

---

## API

### Start the API

**Option A — Development:**
```bash
source ~/.venv/bin/activate
cd /mnt/c/AI_Projects/Cascade_
python restore.py
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

**Option B — Docker Compose:**
```bash
docker-compose up --build
```

### Endpoints

**`GET /health`**
```json
{
  "status": "healthy",
  "qdrant_connected": true,
  "qdrant_vector_count": 4146010,
  "embedding_model_loaded": true,
  "groq_api_key_set": true
}
```

**`POST /query`**
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the blast radius if MS_58845 goes down?"}'
```

```json
{
  "query": "What is the blast radius if MS_58845 goes down?",
  "intent": "blast_radius",
  "answer": "...",
  "evidence": ["MS_58845 → MS_71712", "MS_58845 → MS_2192"],
  "critic_verdict": "pass",
  "critic_reason": "All named services appear in retrieved context",
  "iterations": 1,
  "retrieval_time_ms": 87.3,
  "generation_time_ms": 2667.87,
  "total_time_ms": 3891.2
}
```

**Interactive docs:** `http://localhost:8000/docs`

---

## Tech Stack

| Layer | Technology |
|---|---|
| Distributed ETL | PySpark 3.5 |
| Text preparation | PySpark `concat_ws` |
| Embedding | BAAI/bge-small-en-v1.5 via fastembed (ONNX, CPU) |
| Vector store | Qdrant (Docker) |
| Agent framework | LangGraph |
| LLM | Groq API — llama-3.3-70b-versatile (free tier) |
| REST API | FastAPI + Uvicorn |
| Containerization | Docker + Docker Compose |
| Orchestration | Apache Airflow (upcoming) |
| Evaluation | RAGAS (upcoming) |
| Observability | LangSmith (upcoming) |

---

## Hardware

| Device | Role | Specs |
|---|---|---|
| High-end (video editing PC) | ETL + Embedding | RTX 3060 Ti, 32GB RAM, WSL2 |
| Low-end (laptop) | API serving + Agent | Ryzen 5 5500U, 8GB RAM, no GPU, WSL2 |

The entire serving stack (Qdrant + FastAPI + LangGraph) runs on the low-end device.
The high-end device ran the one-time ETL and embedding job, exported a 7GB Qdrant snapshot,
and the snapshot was transferred via hard disk.

---

## Key Design Decisions

**Why no chunking?**
Each RPC record is already an atomic unit — one caller, one callee, one latency value.
Chunking would introduce artificial boundaries inside something already indivisible.
One record = one embedding = one retrieval unit. Average chunk: 164 characters, 24 words.

**Why diversity sampling?**
High-frequency service pairs account for millions of near-identical calls.
The stratified sampler guarantees every unique service relationship is preserved,
prioritizes anomalous calls (`is_slow=True`), and caps each pair at 1000 rows
to prevent dominant pairs from crowding out rare failure signals.

**Why Self-RAG over plain RAG?**
The Self-RAG critic validates every service name in the answer against retrieved evidence
before returning it — preventing hallucinated service IDs. The loop is bounded at 3
iterations to stay deterministic. Plain RAG has no such anti-hallucination mechanism.

---

## Project Numbers

```
Raw RPC records ingested:        13,332,356
After cleaning + dedup:          11,325,710
After diversity sampling:         4,146,010
Unique microservices indexed:        17,636
Embedding dimensions:                   384
Vectors in Qdrant:                4,146,010
Snapshot size:                         ~7GB
API response time (warm):          ~3-7 sec
Bugs fixed across all phases:            14
```

---

## Full Documentation

See `KT.md` for complete knowledge transfer documentation including:
- File-by-file explanation
- All bugs found and fixed with before/after code
- Full test results for all phases
- Run order from scratch
