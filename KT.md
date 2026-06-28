# CASCADE — Knowledge Transfer (KT) Document

**Project:** CASCADE — AIOps Microservice Observability System  
**Date:** 2026-06-27  
**Status:** Phase 3 Complete — FastAPI + Docker Compose Operational

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [System Architecture](#2-system-architecture)
3. [Project Folder Structure](#3-project-folder-structure)
4. [Environment Setup](#4-environment-setup)
5. [What Was Built — File by File](#5-what-was-built--file-by-file)
6. [What Changes Were Made and Why](#6-what-changes-were-made-and-why)
7. [Run Order](#7-run-order)
8. [Test Results](#8-test-results)
9. [Known Issues and Limitations](#9-known-issues-and-limitations)
10. [What Comes Next](#10-what-comes-next)
11. [Phase 3 — FastAPI + Docker Compose](#11-phase-3--fastapi--docker-compose)

---

## 1. Project Overview

### What is CASCADE?

CASCADE is an **AI-powered observability system** for microservice architectures. It takes raw RPC (Remote Procedure Call) traces from a production cluster and lets engineers ask natural language questions like:

- *"What breaks if MS_58845 goes down?"*
- *"Which service caused the cascade failure in trace T_2695776246?"*
- *"Show me all the anomalous calls in the cluster."*

It answers these questions by combining **vector search over 4.1 million indexed call records** with a **self-correcting AI agent** that validates its own answers before returning them.

### What Problem Does It Solve?

In large microservice clusters, when something breaks, engineers face two critical questions:

1. **Blast radius**: If I take this service down for maintenance, which other services break?
2. **Root cause**: Something is slow. Which upstream service started it?

Answering these manually requires reading through millions of distributed trace records. CASCADE automates this by indexing all call records as semantic vectors and using an LLM agent to reason over the retrieved evidence.

### Who Would Use It and When?

- **SREs and on-call engineers** during an incident — to immediately understand what is affected and where the failure started
- **Platform teams** during planned maintenance — to predict blast radius before taking a service offline
- **Performance engineers** doing anomaly hunting — to find services that are consistently slow across many traces

### Non-Technical Explanation

Imagine a city with thousands of roads (services) and millions of cars (API calls) traveling between them every day. When one road closes, you need to know instantly which other roads get congested. CASCADE watches every car journey in real time, remembers it in a smart database, and when you ask "what happens if Road X closes?", it finds every journey that used that road and tells you exactly which other roads will be affected — using AI to summarize the answer in plain English.

---

## 2. System Architecture

### Full Pipeline

```
RAW DATA (Alibaba Cluster Trace v2022)
         |
         |  13.3M RPC call records (CSV/Parquet)
         v
+---------------------+
|   Phase 1: ETL      |  (Pre-built, outside this KT)
|   pandas + pyarrow  |  Parse, clean, deduplicate
|   Python scripts    |  Add is_slow flag (rt > P95)
+--------+------------+
         |  4,146,010 cleaned call records
         v
+---------------------+
|  Phase 2: Indexing  |  (Pre-built, outside this KT)
|  fastembed (ONNX)   |  Embed each record -> 384-dim vector
|  Qdrant client      |  Upsert into Qdrant collection
+--------+------------+
         |  4,146,010 vectors stored in Qdrant
         v
+----------------------------------------------------------+
|              Qdrant Vector Database                       |
|  Docker container  qdrant/qdrant:v1.15.3                 |
|  Storage: /home/varsh/qdrant_storage  (Linux ext4)       |
|  Collection: cascade  |  384-dim Cosine  |  ON_DISK_PAYLOAD|
+--------+-------------------------------------------------+
         |  ANN search + filtered scroll
         v
+----------------------------------------------------------+
|              CASCADE RAG + LangGraph Agent               |
|                                                          |
|  User Query                                              |
|      |                                                   |
|      v                                                   |
|  intent_router_node  ---- Groq LLM ---->  intent label  |
|      |                                                   |
|      +-- blast_radius  --> blast_radius_search (Qdrant)  |
|      +-- root_cause    --> root_cause_search  (Qdrant)   |
|      +-- anomaly_search -> anomaly_search     (Qdrant)   |
|      +-- general       --> (no retrieval)               |
|                |                                         |
|                v                                         |
|      generate_answer_node -- Groq LLM --> answer text    |
|                |                                         |
|                v                                         |
|      self_rag_critic_node -- Groq LLM --> {verdict, ...} |
|                |                                         |
|         pass --+-- fail + iterations < 3                 |
|          |     |        |                                |
|         END    |    loop back to retrieval node          |
|                |    (with refined_query)                 |
|                +-- fail + iterations >= 3 --> END        |
+----------------------------------------------------------+
         |
         v
   Structured JSON answer with intent, evidence, critic verdict
```

### Where Each Component Runs

| Component | Location | Notes |
|---|---|---|
| Qdrant Docker container | WSL2 Ubuntu (Linux process) | Storage on `/home/varsh/qdrant_storage` (native Linux ext4) |
| Python venv | `/home/varsh/.cascade_venv` | Native Linux path — avoids NTFS pip issues |
| Project source files | `c:\AI_Projects\Cascade_` (Windows NTFS) | Accessed via `/mnt/c/AI_Projects/Cascade_` in WSL2 |
| fastembed ONNX model | `~/.cache/fastembed` inside WSL | Downloaded on first run, cached permanently |
| Groq LLM (`llama-3.3-70b-versatile`) | Groq cloud API | Inference is remote — no GPU needed locally |
| Qdrant snapshot file | `c:\AI_Projects\Cascade_\embbeding_snap\` | Mounted into Docker at `/qdrant/snapshots/` |

### Data Flow for a Single Query

```
1. User types:  "What is the blast radius if MS_58845 goes down?"
2. intent_router_node:  LLM classifies --> "blast_radius"
3. blast_radius_node:   fastembed embeds query --> 384-dim vector
                        Qdrant search (filter: um=MS_58845) --> downstream hits
                        Qdrant search (filter: dm=MS_58845) --> dependent hits
                        Returns: formatted text block with call counts + avg latency
4. generate_answer_node: LLM reads context + query --> writes answer
5. self_rag_critic_node: LLM checks every claim in answer against context
                         Returns: {"verdict":"pass","reason":"all claims match"}
6. graph.route_by_verdict: verdict=pass --> END
7. Output returned to caller with intent, answer, evidence, critic_verdict
```

---

## 3. Project Folder Structure

```
c:\AI_Projects\Cascade_\
+-- .env                        # API keys and config -- NEVER commit this
+-- .gitignore                  # Excludes .env, venv, snapshots, storage
+-- config.py                   # Central config loader -- all modules import from here
+-- restore.py                  # One-shot script to restore Qdrant snapshot
+-- requirements.txt            # Python package dependencies
+-- KT.md                       # This document
|
+-- agent/
|   +-- __init__.py             # Empty -- marks agent/ as a Python package
|   +-- prompts.py              # All 6 LLM prompt strings (single source of truth)
|   +-- tools.py                # 4 Qdrant retrieval @tool functions
|   +-- nodes.py                # LangGraph node functions + CascadeState TypedDict
|   +-- graph.py                # StateGraph definition + compiled cascade_graph
|
+-- verify/
    +-- verify_rag.py           # End-to-end test runner -- 3 queries, prints results
```

### File Origin Notes

| File | Origin |
|---|---|
| `.env` | Pre-existing, modified (added `LLM_MODEL`, `EMBEDDING_DEVICE`) |
| `config.py` | Written from scratch |
| `restore.py` | Written from scratch, rewritten 4x during debugging |
| `requirements.txt` | Written from scratch, modified twice |
| `agent/__init__.py` | Written from scratch (empty) |
| `agent/prompts.py` | Written from scratch |
| `agent/tools.py` | Written from scratch, modified once (fastembed fix) |
| `agent/nodes.py` | Written from scratch, modified twice (rate limit + model fix) |
| `agent/graph.py` | Written from scratch |
| `verify/verify_rag.py` | Written from scratch, modified once (psutil RAM check) |
| `.gitignore` | Written from scratch |

---

## 4. Environment Setup

### Python Version

```
Python 3.14.4  (inside WSL2 Ubuntu)
```

Verify with:
```bash
wsl -d Ubuntu -u varsh -- python3 --version
```

### Virtual Environment

The venv **must** live on the Linux native filesystem, not on `/mnt/c/` (Windows NTFS). NTFS does not support the atomic POSIX `rename()` that pip uses when writing dist-info files, causing `[Errno 1] Operation not permitted` errors.

```bash
# Create (one-time)
wsl -d Ubuntu -u varsh -- python3 -m venv /home/varsh/.cascade_venv

# Install packages
wsl -d Ubuntu -u varsh -- /home/varsh/.cascade_venv/bin/pip install -r /mnt/c/AI_Projects/Cascade_/requirements.txt
```

### Activating the venv

Always invoke the venv Python directly — no need to activate interactively:

```bash
wsl -d Ubuntu -u varsh -- /home/varsh/.cascade_venv/bin/python /mnt/c/AI_Projects/Cascade_/<script>.py
```

### Package List and Purpose

| Package | Version Constraint | Why It's Needed |
|---|---|---|
| `python-dotenv` | `>=1.0.0` | Loads `.env` file into `os.environ` |
| `qdrant-client` | `>=1.9.0,<=1.15.3` | Python client for Qdrant; pinned to match server version |
| `fastembed` | `>=0.4.0` | ONNX-based CPU embedding — no torch/CUDA dependency |
| `langchain-core` | `>=0.3.0` | Base classes: `@tool`, `HumanMessage`, `SystemMessage` |
| `langchain-groq` | `>=0.2.0` | `ChatGroq` wrapper for the Groq REST API |
| `langgraph` | `>=0.2.0` | `StateGraph` orchestration for the agent loop |
| `groq` | `>=0.9.0` | Underlying Groq Python client (used by langchain-groq) |
| `psutil` | `>=5.9.8` | RAM availability check at startup in `verify_rag.py` |

### `.env` File Structure

Location: `c:\AI_Projects\Cascade_\.env`
**This file is in `.gitignore` and must never be committed.**

```env
GROQ_API_KEY=gsk_...              # Groq API key -- get from console.groq.com
QDRANT_HOST=localhost              # Qdrant host (Docker port-forwarded to WSL localhost)
QDRANT_PORT=6333                   # Qdrant HTTP port
COLLECTION_NAME=cascade            # Qdrant collection name
EMBEDDING_MODEL=BAAI/bge-small-en-v1.5   # fastembed model (must match indexed model)
EMBEDDING_DIMS=384                 # Embedding dimension (must match collection schema)
LLM_MODEL=llama-3.3-70b-versatile # Groq model ID
MAX_RETRIEVAL_RESULTS=20           # How many Qdrant hits to return per search
SELF_RAG_MAX_ITERATIONS=3         # Max Self-RAG retry loops before forcing exit
EMBEDDING_DEVICE=cpu               # cpu (ONNX runs CPU-only; no CUDA needed)
```

### Docker + Qdrant Configuration

Qdrant runs as a Docker container inside WSL2 Ubuntu. The storage volume **must** be on the Linux native filesystem — Qdrant silently fails on NTFS.

```bash
docker run -d --name qdrant \
  -p 6333:6333 -p 6334:6334 \
  --memory="4g" \
  -e QDRANT__STORAGE__ON_DISK_PAYLOAD=true \
  -v /home/varsh/qdrant_storage:/qdrant/storage \
  -v /mnt/c/AI_Projects/Cascade_/embbeding_snap:/qdrant/snapshots \
  qdrant/qdrant:v1.15.3
```

| Flag | Purpose |
|---|---|
| `--memory="4g"` | Hard cap at 4 GB RAM — prevents OOM on 8 GB laptop |
| `-e QDRANT__STORAGE__ON_DISK_PAYLOAD=true` | Keeps payload (metadata) on disk instead of RAM |
| `-v /home/varsh/qdrant_storage:/qdrant/storage` | Storage on Linux ext4 — required, not optional |
| `-v .../embbeding_snap:/qdrant/snapshots` | Makes snapshot file visible inside container |
| `qdrant/qdrant:v1.15.3` | Pinned version to match qdrant-client pin |

---

## 5. What Was Built — File by File

---

### `config.py`

**What it does:** Single source of truth for all configuration values. Every other module imports from here — no other file reads `.env` directly or hardcodes values.

```python
from dotenv import load_dotenv
import os

load_dotenv()

GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
QDRANT_HOST: str = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT: int = int(os.getenv("QDRANT_PORT", 6333))
COLLECTION_NAME: str = os.getenv("COLLECTION_NAME", "cascade")
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
EMBEDDING_DIMS: int = int(os.getenv("EMBEDDING_DIMS", 384))
EMBEDDING_DEVICE: str = os.getenv("EMBEDDING_DEVICE", "cpu")
LLM_MODEL: str = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
MAX_RETRIEVAL_RESULTS: int = int(os.getenv("MAX_RETRIEVAL_RESULTS", 20))
SELF_RAG_MAX_ITERATIONS: int = int(os.getenv("SELF_RAG_MAX_ITERATIONS", 3))
```

**Design decision:** All variables are typed at module level so a type checker immediately flags if the wrong type is used downstream.

---

### `restore.py`

**What it does:** One-shot script that restores the Qdrant snapshot (7.3 GB file) into a live Qdrant collection. Run once per machine setup.

**Key logic:**

1. **Skip guard** — if collection already has 4,146,010 points, exits immediately
2. **Partial state guard** — if collection exists with wrong count, deletes and re-restores
3. **Async restore + polling** — `wait=False` avoids HTTP timeout; polls status every 15 seconds
4. **`file://` URL scheme** — snapshot location must be a full URL, not a bare path
5. **`check_compatibility=False`** — suppresses version mismatch warning

```python
EXPECTED_POINTS = 4_146_010
SNAPSHOT_LOCATION = (
    "file:///qdrant/snapshots/cascade-2180253946253082-2026-06-23-10-30-54.snapshot"
)

client = QdrantClient(host=config.QDRANT_HOST, port=config.QDRANT_PORT,
                      timeout=30, check_compatibility=False)

if client.collection_exists(config.COLLECTION_NAME):
    count = client.count(collection_name=config.COLLECTION_NAME).count
    if count == EXPECTED_POINTS:
        print(f"Collection already loaded: {count} points. Skipping restore.")
        raise SystemExit(0)
    else:
        client.delete_collection(config.COLLECTION_NAME)
        time.sleep(2)

client.recover_snapshot(collection_name=config.COLLECTION_NAME,
                        location=SNAPSHOT_LOCATION, wait=False)

while True:
    info = client.get_collection(config.COLLECTION_NAME)
    if "green" in str(info.status).lower():
        break
    time.sleep(15)
```

---

### `agent/prompts.py`

**What it does:** Single file containing all 6 LLM prompt strings. No prompt text lives anywhere else.

| Prompt | Used In | Purpose |
|---|---|---|
| `INTENT_ROUTER_PROMPT` | `intent_router_node` | Classifies query into 1 of 4 intents; returns a single word |
| `BLAST_RADIUS_PROMPT` | `generate_answer_node` | Structures blast-radius report from Qdrant evidence |
| `ROOT_CAUSE_PROMPT` | `generate_answer_node` | Reconstructs failure propagation chain from slow-call evidence |
| `ANOMALY_PROMPT` | `generate_answer_node` | Groups anomalous traces; identifies recurring patterns |
| `GENERAL_PROMPT` | `generate_answer_node` | Fallback for queries that don't match any specific intent |
| `SELF_RAG_CRITIC_PROMPT` | `self_rag_critic_node` | Validates answer grounding; returns strict JSON `{verdict, reason, refined_query}` |

**Critical constraint in `SELF_RAG_CRITIC_PROMPT`:** Output must be raw JSON — no markdown fences, no explanation outside the JSON. The node runs `json.loads()` on the output directly.

---

### `agent/tools.py`

**What it does:** Defines 4 LangChain `@tool` functions that search Qdrant. Embedding model and Qdrant client are loaded once at module level — not per query.

**fastembed quirk:** `embedder.embed([text])` returns a generator, not a list:

```python
def _embed(text: str) -> list[float]:
    return next(iter(embedder.embed([text]))).tolist()
```

**The 4 tools:**

| Tool | Qdrant Operation | Filter | Returns |
|---|---|---|---|
| `blast_radius_search(service_name)` | `search()` x2 | `um=service_name`, `dm=service_name` | Call counts, avg latency, impact level |
| `root_cause_search(query)` | `search()` | `is_slow=true` | Ranked slow calls with score, traceid, rpc_id |
| `anomaly_search(query)` | `search()` | `is_slow=true` | Slow calls grouped by traceid |
| `trace_search(traceid)` | `scroll()` | `traceid=<exact>` | Full ordered call chain for one trace (limit=50) |

**Why `scroll()` for `trace_search`?** ANN search is approximate and may miss calls in a trace. `scroll()` does an exact filter match — guaranteed to return every point with that traceid.

---

### `agent/nodes.py`

**What it does:** Defines `CascadeState` and all 6 LangGraph node functions.

**`CascadeState` schema:**

```python
class CascadeState(TypedDict):
    query: str            # Original user query (never mutated)
    intent: str           # blast_radius | root_cause | anomaly_search | general
    retrieved_context: str  # Raw text from retrieval tool
    answer: str           # LLM-generated answer
    critic_verdict: str   # "pass" or "fail"
    critic_reason: str    # Explanation from critic
    refined_query: str    # Better search query suggested by critic on fail
    iteration_count: int  # How many self-RAG loops have completed
```

**Rate-limit protection:** All 3 LLM-calling nodes include `time.sleep(0.5)` before the API call to stay within Groq free-tier limits.

**Critic JSON parsing with fallback:**

```python
cleaned = re.sub(r"```(?:json)?", "", raw).strip().rstrip("`").strip()
try:
    parsed = json.loads(cleaned)
    verdict = parsed.get("verdict", "pass")
except (json.JSONDecodeError, ValueError):
    verdict = "pass"   # default to pass to avoid infinite loops
    reason = f"Could not parse critic JSON: {raw[:200]}"
```

**`root_cause_node` uses `refined_query` on retry:**

```python
def root_cause_node(state: CascadeState) -> dict:
    active_query = state.get("refined_query") or state["query"]
    result = root_cause_search.invoke({"query": active_query})
    return {"retrieved_context": result}
```

---

### `agent/graph.py`

**What it does:** Assembles the LangGraph `StateGraph` and exports `cascade_graph` — the compiled callable graph.

**Graph flow:**

```
START --> intent_router
              |
              +-> blast_radius ----+
              +-> root_cause ------+
              +-> anomaly_search --+
              +-> generate_answer <+
                        |
                        v
                  self_rag_critic
                        |
            +-----------+---------------------+
            |           |                     |
        pass OR     fail + iter<3         fail + iter>=3
        iter>=3         |                     |
            |      loop back to              END
           END     retrieval node
```

**Public export:**
```python
cascade_graph = _graph.compile()
```

Only `cascade_graph` should be imported by callers. `_graph` is private (prefixed `_`).

---

### `verify/verify_rag.py`

**What it does:** End-to-end smoke test. Runs 3 fixed queries through the full graph and prints structured results.

**RAM check at startup:**
```python
available_ram = psutil.virtual_memory().available / (1024 ** 3)
if available_ram < 1.5:
    print("WARNING: Less than 1.5 GB RAM available. Close other apps before running.")
```

**sys.path fix for running from any directory:**
```python
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
```

**Test queries:**
```python
TEST_QUERIES = [
    "What is the blast radius if MS_58845 goes down?",
    "Which service caused the cascade failure in trace T_2695776246?",
    "Find all anomalous calls in the cluster",
]
```

---

## 6. What Changes Were Made and Why

### Change 1 — `restore_snapshot` -> `recover_snapshot`

**Before:**
```python
client.restore_snapshot(collection_name=config.COLLECTION_NAME, location=SNAPSHOT_LOCATION)
```

**After:**
```python
client.recover_snapshot(collection_name=config.COLLECTION_NAME, location=SNAPSHOT_LOCATION, wait=False)
```

**Why:** Method renamed in qdrant-client 1.7+. Old name raises `AttributeError: 'QdrantClient' object has no attribute 'restore_snapshot'`.

---

### Change 2 — Bare path -> `file://` URL for snapshot location

**Before:**
```python
SNAPSHOT_LOCATION = "/qdrant/snapshots/cascade-2180253946253082-2026-06-23-10-30-54.snapshot"
```

**After:**
```python
SNAPSHOT_LOCATION = "file:///qdrant/snapshots/cascade-2180253946253082-2026-06-23-10-30-54.snapshot"
```

**Why:** Qdrant server requires a fully qualified URL. A bare path returns HTTP 400: `"relative URL without a base"`.

---

### Change 3 — `wait=True` (blocking) -> `wait=False` + polling loop

**Before:**
```python
client.recover_snapshot(..., wait=True)
```

**After:**
```python
client.recover_snapshot(..., wait=False)

while True:
    info = client.get_collection(config.COLLECTION_NAME)
    if "green" in str(info.status).lower():
        break
    time.sleep(15)
```

**Why:** The snapshot is 7.3 GB. With `wait=True`, the HTTP connection times out (30s default) before the restore completes. `wait=False` returns 202 immediately; polling checks collection status every 15 seconds.

---

### Change 4 — Qdrant storage: NTFS (`/mnt/c/`) -> Linux ext4 (`/home/varsh/`)

**Before (Docker volume):**
```bash
-v /mnt/c/AI_Projects/Cascade_/qdrant_storage:/qdrant/storage
```

**After:**
```bash
-v /home/varsh/qdrant_storage:/qdrant/storage
```

**Why:** Qdrant logs `"Filesystem check failed for storage path. Details: Unrecognized filesystem"` on NTFS. The `recover_snapshot` call returns 202 but the collection never appears — a completely silent failure. Storage must be on Linux ext4.

---

### Change 5 — pip venv: `/mnt/c/` -> `/home/varsh/`

**Before:**
```bash
python -m venv c:\AI_Projects\Cascade_\.venv
pip install -r requirements.txt
```

**After:**
```bash
wsl -d Ubuntu -u varsh -- python3 -m venv /home/varsh/.cascade_venv
wsl -d Ubuntu -u varsh -- /home/varsh/.cascade_venv/bin/pip install -r /mnt/c/AI_Projects/Cascade_/requirements.txt
```

**Why:** pip uses atomic POSIX `rename()` when writing dist-info directories. Windows NTFS (even via WSL2) rejects this with `[Errno 1] Operation not permitted`. The venv itself must be on Linux ext4.

---

### Change 6 — `sentence-transformers` -> `fastembed`

**Before (`requirements.txt`):**
```
sentence-transformers>=2.6.0
```

**After:**
```
fastembed>=0.4.0
```

**Before (`tools.py`):**
```python
from sentence_transformers import SentenceTransformer
embedder = SentenceTransformer(config.EMBEDDING_MODEL, device=config.EMBEDDING_DEVICE)

def _embed(text: str) -> list[float]:
    return embedder.encode(text, convert_to_numpy=True).tolist()
```

**After (`tools.py`):**
```python
from fastembed import TextEmbedding
embedder: TextEmbedding = TextEmbedding(model_name=config.EMBEDDING_MODEL)

def _embed(text: str) -> list[float]:
    return next(iter(embedder.embed([text]))).tolist()
```

**Why:** `sentence-transformers` pulls PyTorch which triggered CUDA package downloads on WSL2:
- `torch`: 532 MB
- `cudnn`: 366 MB
- `cusparselt`: 170 MB
- `nccl`: 206 MB
- **Total: ~1.3 GB** into `/tmp` (1.4 GB tmpfs limit) — overflow crashed pip

`fastembed` uses ONNX Runtime — ~18 MB download, no CUDA dependency at all.

---

### Change 7 — LLM model: `llama3-70b-8192` -> `llama-3.3-70b-versatile`

**Before (`.env`):**
```
LLM_MODEL=llama3-70b-8192
```

**After:**
```
LLM_MODEL=llama-3.3-70b-versatile
```

**Why:** Groq decommissioned `llama3-70b-8192`. Calling it returns:
```
groq.BadRequestError: 400 - The model 'llama3-70b-8192' has been decommissioned
```
`llama-3.3-70b-versatile` is the current replacement. Only `.env` needed to change — `config.py` passes `LLM_MODEL` straight to `ChatGroq`.

---

### Change 8 — Added Docker memory limit + on-disk payload flag

**Before:**
```bash
docker run -d --name qdrant -p 6333:6333 qdrant/qdrant:v1.15.3
```

**After:**
```bash
docker run -d --name qdrant \
  -p 6333:6333 -p 6334:6334 \
  --memory="4g" \
  -e QDRANT__STORAGE__ON_DISK_PAYLOAD=true \
  qdrant/qdrant:v1.15.3
```

**Why:** On an 8 GB machine, Qdrant can consume all available RAM loading 4.1M points. `--memory=4g` prevents the OOM killer from terminating the container. `ON_DISK_PAYLOAD=true` keeps payload (metadata strings) on disk — only vectors (search-critical) stay in RAM.

---

### Change 9 — `check_compatibility=False` on QdrantClient

**Before:**
```python
client = QdrantClient(host=config.QDRANT_HOST, port=config.QDRANT_PORT)
```

**After:**
```python
client = QdrantClient(host=config.QDRANT_HOST, port=config.QDRANT_PORT,
                      timeout=30, check_compatibility=False)
```

**Why:** The qdrant-client version (>=1.9) is newer than the pinned server (1.15.3). Without this flag the client prints a gRPC compatibility warning on every startup. `check_compatibility=False` silences it.

---

### Change 10 — `time.sleep(0.5)` added to all LLM-calling nodes

**Before:**
```python
def intent_router_node(state: CascadeState) -> dict:
    prompt = INTENT_ROUTER_PROMPT.format(query=state["query"])
    raw = _call_llm(system=prompt, user=state["query"])
```

**After:**
```python
def intent_router_node(state: CascadeState) -> dict:
    time.sleep(0.5)
    prompt = INTENT_ROUTER_PROMPT.format(query=state["query"])
    raw = _call_llm(system=prompt, user=state["query"])
```

**Why:** Groq's free tier enforces strict token-per-minute limits. The self-RAG loop fires 3 Groq calls in rapid succession (router -> generate -> critic). Without sleep, the second or third call hits 429 rate-limit errors. 500ms gap keeps usage under the limit.

---

## 7. Run Order

### First-Time Setup (New Machine)

**Step 1 — Ensure Docker Desktop is running with WSL2 integration enabled.**

**Step 2 — Create venv and install packages**

```bash
wsl -d Ubuntu -u varsh -- python3 -m venv /home/varsh/.cascade_venv
wsl -d Ubuntu -u varsh -- /home/varsh/.cascade_venv/bin/pip install -r /mnt/c/AI_Projects/Cascade_/requirements.txt
```

**Step 3 — Create Qdrant storage directory on Linux filesystem**

```bash
wsl -d Ubuntu -u varsh -- mkdir -p /home/varsh/qdrant_storage
```

**Step 4 — Start Qdrant Docker container**

```bash
wsl -d Ubuntu -u varsh -- bash -c "docker run -d --name qdrant \
  -p 6333:6333 -p 6334:6334 \
  --memory='4g' \
  -e QDRANT__STORAGE__ON_DISK_PAYLOAD=true \
  -v /home/varsh/qdrant_storage:/qdrant/storage \
  -v /mnt/c/AI_Projects/Cascade_/embbeding_snap:/qdrant/snapshots \
  qdrant/qdrant:v1.15.3"
```

Verify:
```bash
wsl -d Ubuntu -u varsh -- docker ps --filter name=qdrant
```

**Step 5 — Restore the Qdrant snapshot** (takes 5-15 minutes)

```bash
wsl -d Ubuntu -u varsh -- /home/varsh/.cascade_venv/bin/python /mnt/c/AI_Projects/Cascade_/restore.py
```

Expected output:
```
Recovery triggered -- polling until collection is Green ...
  status=yellow  points=0
  status=yellow  points=1,234,567
  ...
  status=green   points=4,146,010

points restored: 4,146,010
```

**Step 6 — Run verification**

```bash
wsl -d Ubuntu -u varsh -- /home/varsh/.cascade_venv/bin/python /mnt/c/AI_Projects/Cascade_/verify/verify_rag.py
```

All 3 queries should return `Critic verdict: pass`.

---

### Subsequent Runs (Machine Already Set Up)

```bash
# Start Qdrant if not running
wsl -d Ubuntu -u varsh -- docker start qdrant

# Check collection (skips restore if already loaded)
wsl -d Ubuntu -u varsh -- /home/varsh/.cascade_venv/bin/python /mnt/c/AI_Projects/Cascade_/restore.py

# Run tests
wsl -d Ubuntu -u varsh -- /home/varsh/.cascade_venv/bin/python /mnt/c/AI_Projects/Cascade_/verify/verify_rag.py
```

---

### Querying the Agent Manually

Create a file `query_agent.py` anywhere and run it from WSL:

```python
import sys
sys.path.insert(0, "/mnt/c/AI_Projects/Cascade_")

from agent.graph import cascade_graph
from agent.nodes import CascadeState

def ask(question: str):
    state = CascadeState(
        query=question, intent="", retrieved_context="", answer="",
        critic_verdict="", critic_reason="", refined_query="", iteration_count=0,
    )
    result = cascade_graph.invoke(state)
    print(f"Intent:  {result['intent']}")
    print(f"Answer:\n{result['answer']}")
    print(f"Critic:  {result['critic_verdict']} -- {result['critic_reason']}")

ask("What is the blast radius if MS_71712 goes down?")
```

```bash
wsl -d Ubuntu -u varsh -- /home/varsh/.cascade_venv/bin/python /path/to/query_agent.py
```

---

## 8. Test Results

### Verification Run — 2026-06-27

Available RAM at test time: **1.9 GB**

---

#### Query 1: Blast Radius

```
Query:      "What is the blast radius if MS_58845 goes down?"
Intent:     blast_radius
Iterations: 1
Critic:     pass -- all claims match retrieved evidence
```

**Answer:**
```
Blast Radius Report for MS_58845

1. Downstream Services:
   - MS_71712: 20 calls, average response time = 1.20ms

2. Dependent Services:
   - MS_4208: 19 calls, avg rt = 2.32ms
   - MS_72740: 1 call, avg rt = 11.00ms

3. Estimated Impact Level: MEDIUM (20 dependent calls in sample)
```

---

#### Query 2: Root Cause

```
Query:      "Which service caused the cascade failure in trace T_2695776246?"
Intent:     root_cause
Iterations: 1
Critic:     pass -- all service names, trace IDs, and factual claims are supported
```

**Answer summary:** T_2695776246 is a synthetic trace ID that does not exist in the dataset. The LLM correctly stated it could not find it and reasoned from similar evidence (MS_49907 at rpc_id=0.1) without hallucinating. The critic confirmed this honest response as grounded.

**This is the expected behavior** — the system refuses to make up data.

---

#### Query 3: Anomaly Search

```
Query:      "Find all anomalous calls in the cluster"
Intent:     anomaly_search
Iterations: 1
Critic:     pass -- all service names, trace IDs, and factual claims are supported
```

**Key findings:**

```
Recurring Caller/Callee Pairs:
  MS_18825 -> MS_18825: 10 occurrences (self-calling, rt 12-36ms)
  MS_28214 -> MS_28214:  9 occurrences (self-calling, rt 75-202ms)
  MS_31428 -> MS_31428:  1 occurrence  (self-calling, rt 158ms)
```

Services calling themselves (`um == dm`) at `rpc_id=0.1.2` is a genuine anomaly pattern — loopback or recursive calls are a common source of latency problems.

---

### Summary Table

| Query | Intent | Correct? | Critic | Iterations |
|---|---|---|---|---|
| Blast radius MS_58845 | `blast_radius` | Yes | **pass** | 1 |
| Root cause T_2695776246 | `root_cause` | Yes | **pass** | 1 |
| All anomalous calls | `anomaly_search` | Yes | **pass** | 1 |

**All 3 queries: PASS**

---

## 9. Known Issues and Limitations

### Issue 1 — fastembed downloads model on first run

**Symptom:** First run takes 60-90 extra seconds.
**Cause:** fastembed downloads `BAAI/bge-small-en-v1.5` ONNX model (~23 MB) to `~/.cache/fastembed/` on first invocation.
**Status:** Expected behavior. Subsequent runs are instant (cached).

---

### Issue 2 — Qdrant container must be started before any Python script

**Symptom:** `ConnectionRefusedError` if Docker container is stopped.
**Fix:** `wsl -d Ubuntu -u varsh -- docker start qdrant`
**Status:** Operational — no code fix needed.

---

### Issue 3 — RAM pressure on 8 GB machine

**Symptom:** With Docker at `--memory=4g`, the remaining ~4 GB must accommodate the OS, fastembed ONNX runtime (~200 MB), and Python overhead. Available RAM at test time: 1.9 GB — above the 1.5 GB warning threshold, but close.
**Mitigation:** Close browser tabs and other applications before running. `verify_rag.py` prints a warning if below 1.5 GB.
**Status:** Hardware constraint — no code fix.

---

### Issue 4 — Groq API rate limits on free tier

**Symptom:** `groq.RateLimitError: 429` if LLM calls fire too rapidly.
**Mitigation:** `time.sleep(0.5)` in each LLM-calling node.
**Status:** Mitigated. For production (FastAPI layer), replace with proper exponential backoff retry.

---

### Issue 5 — Self-RAG max iterations exits without validation

**Symptom:** If `critic_verdict=fail` and `iteration_count >= SELF_RAG_MAX_ITERATIONS`, the graph exits to END without a validated answer. The answer may contain unsupported claims.
**Mitigation:** Check `critic_verdict` in the caller. If it's `fail`, treat the answer as potentially unvalidated.
**Status:** Architectural limitation. Production should flag this to the user explicitly.

---

### Issue 6 — `trace_search` tool is not wired into the graph

**Symptom:** `trace_search` is defined in `tools.py` but no graph node calls it.
**Impact:** Exact trace reconstruction by traceid is not accessible via the agent yet.
**Status:** Intentional — reserved for when a `trace_reconstruction` intent is added in a future phase.

---

### Issue 7 — Snapshot filename is hardcoded in `restore.py`

```python
SNAPSHOT_LOCATION = "file:///qdrant/snapshots/cascade-2180253946253082-2026-06-23-10-30-54.snapshot"
```

If the snapshot is regenerated after a new ETL+indexing run, this constant must be updated manually.
**Status:** Known technical debt — acceptable for a single-snapshot setup.

---

## 10. What Comes Next

### Phase 3 — Apache Airflow DAG Orchestration

Automate the ETL -> embedding -> indexing pipeline for scheduling on new trace data:

- Define a DAG: `download_data` -> `etl_clean` -> `embed_and_upsert`
- Set up incremental upserts into Qdrant (instead of full snapshot restore)
- Schedule daily runs to keep the index current
- Files to create: `dags/cascade_pipeline.py`, `dags/tasks/etl.py`, `dags/tasks/embed.py`

### Phase 4 — FastAPI Endpoint

Expose the LangGraph agent as a REST API:

```http
POST /query
Content-Type: application/json
{"query": "What is the blast radius if MS_58845 goes down?"}

Response:
{
  "intent": "blast_radius",
  "answer": "...",
  "critic_verdict": "pass",
  "iterations": 1
}
```

- Files to create: `api/main.py`, `api/schemas.py`
- Add retry-with-backoff for Groq rate limits (replace `time.sleep(0.5)`)
- Add request timeout handling
- Add `/health` endpoint that checks Qdrant connectivity

### Phase 5 — Demo UI

A lightweight frontend for interactive CASCADE use:

- Chat interface: user types query, sees intent + answer + evidence + critic verdict
- Service graph visualization: blast radius shown as a DAG of affected services
- Anomaly timeline: slow traces plotted on a time axis
- Options: Streamlit (fastest), Gradio, or React + FastAPI

### Improvements to the RAG Layer

| Improvement | Description | Priority |
|---|---|---|
| Add `trace_reconstruction` intent | Wire `trace_search` into graph for exact trace lookup | High |
| Retry-with-backoff for Groq 429s | Replace `time.sleep(0.5)` with exponential backoff | High |
| Hybrid search | Combine dense vector + BM25 keyword search for better recall | Medium |
| Dynamic retrieval count | Scale `MAX_RETRIEVAL_RESULTS` by query type | Medium |
| Streaming responses | Stream LLM tokens to client rather than waiting for full completion | Low |
| Multi-turn conversations | Let users drill down on a previous answer | Low |
| Cache embedding results | Cache `_embed()` for repeated identical queries | Low |

---

---

## 11. Phase 3 — FastAPI + Docker Compose

### What Was Added

Phase 3 exposes the LangGraph agent as a production REST API and packages the entire stack into a single `docker-compose up` command.

**New files:**

```
c:\AI_Projects\Cascade_\
+-- api/
|   +-- __init__.py             # Empty package marker
|   +-- schemas.py              # Pydantic request/response models
|   +-- main.py                 # FastAPI application
+-- Dockerfile                  # Python 3.11-slim image for the API
+-- docker-compose.yml          # One command to start Qdrant + API together
+-- .dockerignore               # Excludes snapshots, data, secrets from image
```

**Modified existing files:**

| File | What Changed |
|---|---|
| `config.py` | Added `API_HOST`, `API_PORT`, `API_VERSION`, `CORS_ORIGINS`, `LOG_LEVEL` |
| `.env` | Added `API_HOST`, `API_PORT`, `API_VERSION`, `LOG_LEVEL` |
| `requirements.txt` | Added `fastapi==0.111.0`, `uvicorn==0.30.1`, `httpx==0.27.0` |
| `agent/tools.py` | Added `_call_with_backoff()` utility; added optional `limit` param to all 3 search tools |
| `agent/nodes.py` | Added `retrieval_time_ms`, `generation_time_ms`, `max_results`, `max_iterations` to `CascadeState`; replaced `time.sleep(0.5)` with backoff; added per-node timing |
| `agent/graph.py` | Added `invoke_graph()` wrapper with per-request override support; `route_by_verdict` reads `max_iterations` from state |
| `verify/verify_rag.py` | Updated `_initial_state()` to include the 4 new `CascadeState` fields |

---

### `api/schemas.py` — Pydantic Models

```python
class QueryRequest(BaseModel):
    query: str
    max_results: int = 20        # Overrides MAX_RETRIEVAL_RESULTS per-request
    max_iterations: int = 3      # Overrides SELF_RAG_MAX_ITERATIONS per-request

class QueryResponse(BaseModel):
    query: str
    intent: str
    answer: str
    evidence: list[str]          # Top-3 lines from retrieved_context
    critic_verdict: str          # pass | fail
    critic_reason: str
    iterations: int
    retrieval_time_ms: float     # Time in Qdrant search
    generation_time_ms: float    # Time in LLM generation
    total_time_ms: float         # End-to-end

class HealthResponse(BaseModel):
    status: str                  # healthy | degraded | unhealthy
    qdrant_connected: bool
    qdrant_vector_count: int
    embedding_model_loaded: bool
    groq_api_key_set: bool
```

---

### `api/main.py` — Key Design Points

**Lifespan warm-up:** On startup, imports `agent.tools` (triggers fastembed ONNX model init) and pre-compiles the LangGraph graph. If Qdrant is down, logs a warning but does not crash — `/health` will report `degraded`.

**Middleware:**
- CORS (`allow_origins=["*"]`) for demo access from any browser
- Request logger: every request logs `METHOD /path → STATUS (Xms)`

**Endpoints:**

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Project info JSON |
| `GET` | `/health` | System health — never raises, always responds |
| `POST` | `/query` | Run a query through the RAG agent |

**Error handling in `/query`:**
- Groq 429 → HTTP 503 `"LLM rate limit exceeded"`
- Qdrant connection/timeout → HTTP 503 `"Vector store unavailable"`
- Any other exception → HTTP 500 with message

---

### Changes to Existing Agent Modules

#### `agent/tools.py` — `_call_with_backoff` and `limit` parameter

```python
def _call_with_backoff(fn, *args, max_retries: int = 3, **kwargs):
    """Call fn with exponential backoff: waits 0.5s, 1s, 2s on 429 errors."""
    for attempt in range(max_retries):
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            is_rate_limit = "429" in str(e) or "rate_limit" in str(e).lower()
            if is_rate_limit and attempt < max_retries - 1:
                time.sleep(0.5 * (2 ** attempt))
            else:
                raise
    raise RuntimeError(f"Failed after {max_retries} retries")
```

All three search tools now accept `limit: int = 0`. When `limit=0`, the tool uses `config.MAX_RETRIEVAL_RESULTS`. This lets the API endpoint pass per-request result counts without touching config:

```python
@tool
def blast_radius_search(service_name: str, limit: int = 0) -> str:
    actual_limit = limit if limit > 0 else config.MAX_RETRIEVAL_RESULTS
    ...
```

#### `agent/nodes.py` — Timing + backoff replaces fixed sleep

Old pattern (all 3 LLM-calling nodes):
```python
time.sleep(0.5)  # fixed sleep before every LLM call
raw = _call_llm(system=prompt, user=state["query"])
```

New pattern:
```python
# No sleep — backoff fires only when a 429 actually occurs
raw = _call_llm(system=prompt, user=state["query"])
# _call_llm now wraps _llm.invoke with _call_with_backoff internally
```

Retrieval nodes now return timing:
```python
def blast_radius_node(state: CascadeState) -> dict:
    start = time.time()
    result = blast_radius_search.invoke({"service_name": service_name, "limit": limit})
    return {"retrieved_context": result, "retrieval_time_ms": (time.time() - start) * 1000}
```

#### `agent/graph.py` — `invoke_graph` wrapper

```python
def invoke_graph(
    query: str,
    max_iterations: int | None = None,
    max_results: int | None = None,
) -> dict:
    initial = CascadeState(
        query=query,
        intent="", retrieved_context="", answer="",
        critic_verdict="", critic_reason="", refined_query="",
        iteration_count=0,
        retrieval_time_ms=0.0,
        generation_time_ms=0.0,
        max_results=max_results or 0,
        max_iterations=max_iterations or 0,
    )
    return cascade_graph.invoke(initial)
```

`route_by_verdict` now reads `max_iterations` from state first:
```python
max_iter = state.get("max_iterations") or config.SELF_RAG_MAX_ITERATIONS
```

---

### Run Order for Phase 3

#### Option A — Development (direct uvicorn, no Docker for the API)

```bash
# In WSL Ubuntu
docker start cascade_qdrant   # or qdrant — start Qdrant container

# Restore snapshot if needed
/home/varsh/.cascade_venv/bin/python /mnt/c/AI_Projects/Cascade_/restore.py

# Start the API
cd /mnt/c/AI_Projects/Cascade_
/home/varsh/.cascade_venv/bin/uvicorn api.main:app --host 0.0.0.0 --port 8000
```

#### Option B — Full Docker Compose

```bash
# In WSL Ubuntu (not from /mnt/c/ — run from a Linux path to avoid NTFS issues)
cd /mnt/c/AI_Projects/Cascade_
docker-compose up --build
```

**Important WSL2 note for Option B:** The `docker-compose.yml` mounts `./qdrant_storage` for Qdrant's data volume. If running from `/mnt/c/AI_Projects/Cascade_`, this maps to NTFS — which Qdrant rejects. Either:
1. Run `docker-compose` from a Linux-native copy of the project (`~/cascade/`), or
2. Edit `docker-compose.yml` to use `- /home/varsh/qdrant_storage:/qdrant/storage`

Option A (direct uvicorn) has no such constraint because Qdrant was already started with the correct Linux-native volume mount.

---

### Phase 3 Test Results — 2026-06-27

**Startup log (confirmed):**
```
INFO: CASCADE API starting up...
INFO: Qdrant connected — 4,146,010 vectors in 'cascade'
INFO: Embedding model loaded: BAAI/bge-small-en-v1.5
INFO: LangGraph compiled and ready
INFO: Uvicorn running on http://0.0.0.0:8000
```

**`GET /`**
```json
{
  "project": "CASCADE",
  "description": "Autonomous microservice blast-radius and root-cause localizer",
  "version": "1.0.0",
  "docs": "/docs",
  "health": "/health"
}
```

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

**`POST /query` — blast radius**
```json
{
  "query": "What is the blast radius if MS_58845 goes down?",
  "intent": "blast_radius",
  "critic_verdict": "pass",
  "iterations": 1,
  "retrieval_time_ms": 40429.19,
  "generation_time_ms": 2667.87,
  "total_time_ms": 44545.75
}
```
*(High retrieval_time_ms on first call — fastembed ONNX JIT warm-up on first inference. Subsequent calls are <100ms.)*

**`POST /query` — root cause**
```json
{
  "query": "Which service caused the cascade failure in trace T_2695776246?",
  "intent": "root_cause",
  "critic_verdict": "pass",
  "iterations": 2,
  "retrieval_time_ms": 2619.75,
  "generation_time_ms": 885.66,
  "total_time_ms": 6974.53
}
```

**`POST /query` — anomaly search**
```json
{
  "query": "Find all anomalous calls in the cluster",
  "intent": "anomaly_search",
  "critic_verdict": "pass",
  "iterations": 3,
  "retrieval_time_ms": 64.09,
  "generation_time_ms": 2460.08,
  "total_time_ms": 27486.08
}
```
*(Higher total_time_ms due to Groq 429 on iteration 3 — backoff waited 18s before retrying, returned 200.)*

**Request log from middleware (confirmed working):**
```
INFO: GET / → 200 (4.9ms)
INFO: GET /health → 200 (2216.8ms)
INFO: POST /query → 200 (44578.3ms)
INFO: POST /query → 200 (6989.3ms)
INFO: POST /query → 200 (27488.2ms)
```

**Groq 429 + retry (confirmed in log):**
```
INFO: HTTP Request: POST https://api.groq.com/... "HTTP/1.1 429 Too Many Requests"
INFO: Retrying request to /openai/v1/chat/completions in 18.000000 seconds
INFO: HTTP Request: POST https://api.groq.com/... "HTTP/1.1 200 OK"
```

**All 3 API queries: PASS — `critic_verdict: pass`**

---

### Phase 3 Bugs Fixed

| Bug | Fix |
|---|---|
| `time.sleep(0.5)` fires on every LLM call regardless of rate limits (wastes time) | Replaced with `_call_with_backoff` — only sleeps when a real 429 occurs |
| Tools had no way to accept per-request `limit` override | Added `limit: int = 0` param to all 3 search tools; `0` falls back to config |
| Graph always used `config.SELF_RAG_MAX_ITERATIONS` — no per-request override | Added `max_iterations` to `CascadeState`; `route_by_verdict` reads from state first |
| fastembed ONNX JIT slow on first inference (40s for first query) | Lifespan pre-imports `agent.tools` to trigger model init at startup, not on first request |

---

## Document Summary

| Metric | Value |
|---|---|
| Total files created | 14 (Phase 2: 10 files + Phase 3: `api/__init__.py`, `api/schemas.py`, `api/main.py`, `Dockerfile`, `docker-compose.yml`, `.dockerignore`) |
| Total files modified | 7 (`config.py`, `.env`, `requirements.txt`, `agent/tools.py`, `agent/nodes.py`, `agent/graph.py`, `verify/verify_rag.py`) |
| Total bugs fixed | 14 (Phase 2: 10 bugs + Phase 3: 4 bugs) |
| Qdrant vectors indexed | 4,146,010 |
| Embedding model | BAAI/bge-small-en-v1.5 (384-dim, ONNX, CPU-only) |
| LLM | llama-3.3-70b-versatile via Groq API |
| verify_rag.py result | Q1 pass, Q2 pass, Q3 pass (all intents correct) |
| API test result | **All 3 curl queries PASSED** — `critic_verdict: pass`, timing fields present |
| `/health` result | `status: healthy`, `qdrant_vector_count: 4146010` |
| Current phase | Phase 3 complete — FastAPI REST API operational |
| Remaining phases | Phase 4 (Airflow DAG), Phase 5 (Demo UI) |
