"""Qdrant retrieval tools for CASCADE. Embedding model loaded once at module level."""

import time
from collections import defaultdict
from typing import Any

from fastembed import TextEmbedding
from langchain_core.tools import tool
from qdrant_client import QdrantClient, models

import config

# Load once — never reload per query
embedder: TextEmbedding = TextEmbedding(model_name=config.EMBEDDING_MODEL)

_client: QdrantClient | None = None


def _get_client() -> QdrantClient:
    """Return a cached Qdrant client, creating it on first call."""
    global _client
    if _client is None:
        _client = QdrantClient(
            host=config.QDRANT_HOST,
            port=config.QDRANT_PORT,
            timeout=60,
            check_compatibility=False,
        )
    return _client


def _embed(text: str) -> list[float]:
    """Return the normalized embedding vector for *text*."""
    return next(iter(embedder.embed([text]))).tolist()


def _payload(point: Any) -> dict:
    """Extract payload dict from a search result point."""
    return point.payload or {}


def _call_with_backoff(fn, *args, max_retries: int = 3, **kwargs):
    """Call fn with exponential backoff on rate limit errors (0.5s, 1s, 2s)."""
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


@tool
def blast_radius_search(service_name: str, limit: int = 0) -> str:
    """Search for the blast radius of *service_name*.

    Performs two Qdrant searches:
    1. um == service_name  → downstream services this service calls
    2. dm == service_name  → upstream services that depend on this service

    Returns a human-readable summary with call counts and average latency.
    """
    client = _get_client()
    actual_limit = limit if limit > 0 else config.MAX_RETRIEVAL_RESULTS
    query_text = f"Service {service_name} downstream dependencies and callee services"
    vector = _embed(query_text)

    um_filter = models.Filter(
        must=[
            models.FieldCondition(key="um", match=models.MatchValue(value=service_name))
        ]
    )
    dm_filter = models.Filter(
        must=[
            models.FieldCondition(key="dm", match=models.MatchValue(value=service_name))
        ]
    )

    try:
        downstream_hits = client.search(
            collection_name=config.COLLECTION_NAME,
            query_vector=vector,
            query_filter=um_filter,
            limit=actual_limit,
            with_payload=True,
        )
        dependent_hits = client.search(
            collection_name=config.COLLECTION_NAME,
            query_vector=vector,
            query_filter=dm_filter,
            limit=actual_limit,
            with_payload=True,
        )
    except Exception as exc:
        return f"Qdrant error during blast_radius_search: {exc}"

    downstream: dict[str, list[float]] = defaultdict(list)
    for hit in downstream_hits:
        p = _payload(hit)
        downstream[p.get("dm", "unknown")].append(float(p.get("rt", 0.0)))

    dependents: dict[str, list[float]] = defaultdict(list)
    for hit in dependent_hits:
        p = _payload(hit)
        dependents[p.get("um", "unknown")].append(float(p.get("rt", 0.0)))

    if not downstream and not dependents:
        return f"No RPC calls found for service {service_name}."

    lines: list[str] = [f"BLAST RADIUS for {service_name}", "=" * 40]

    lines.append(f"\nDOWNSTREAM SERVICES ({service_name} calls these):")
    if downstream:
        for svc, rts in sorted(downstream.items(), key=lambda x: -len(x[1])):
            lines.append(f"  {svc}: {len(rts)} calls, avg rt={sum(rts)/len(rts):.2f}ms")
    else:
        lines.append("  (none found in top results)")

    lines.append(f"\nDEPENDENT SERVICES (these call {service_name} — disrupted if it fails):")
    if dependents:
        for svc, rts in sorted(dependents.items(), key=lambda x: -len(x[1])):
            lines.append(f"  {svc}: {len(rts)} calls, avg rt={sum(rts)/len(rts):.2f}ms")
    else:
        lines.append("  (none found in top results)")

    total_impact = sum(len(v) for v in dependents.values())
    impact = "HIGH" if total_impact >= 100 else "MEDIUM" if total_impact >= 10 else "LOW"
    lines.append(f"\nEstimated impact level: {impact} ({total_impact} dependent calls in sample)")

    return "\n".join(lines)


@tool
def root_cause_search(query: str, limit: int = 0) -> str:
    """Semantic search over slow RPC calls to identify root-cause candidates.

    Filters on is_slow=true and returns top results with caller, callee,
    response time, traceid, and rpc_id for chain reconstruction.
    """
    client = _get_client()
    actual_limit = limit if limit > 0 else config.MAX_RETRIEVAL_RESULTS
    vector = _embed(query)

    slow_filter = models.Filter(
        must=[
            models.FieldCondition(key="is_slow", match=models.MatchValue(value=True))
        ]
    )

    try:
        hits = client.search(
            collection_name=config.COLLECTION_NAME,
            query_vector=vector,
            query_filter=slow_filter,
            limit=actual_limit,
            with_payload=True,
        )
    except Exception as exc:
        return f"Qdrant error during root_cause_search: {exc}"

    if not hits:
        return "No slow RPC calls found matching the query."

    lines: list[str] = ["ROOT CAUSE CANDIDATES (slow calls, scored by relevance)", "=" * 55]
    for i, hit in enumerate(hits, 1):
        p = _payload(hit)
        lines.append(
            f"{i}. score={hit.score:.4f} | "
            f"um={p.get('um')} → dm={p.get('dm')} | "
            f"rt={p.get('rt')}ms | "
            f"rpc_id={p.get('rpc_id')} | "
            f"traceid={p.get('traceid')}"
        )

    return "\n".join(lines)


@tool
def anomaly_search(query: str, limit: int = 0) -> str:
    """Semantic search for anomalous (slow) RPC calls, grouped by traceid.

    Returns top anomalous traces with service paths and response times.
    """
    client = _get_client()
    actual_limit = limit if limit > 0 else config.MAX_RETRIEVAL_RESULTS
    vector = _embed(query)

    slow_filter = models.Filter(
        must=[
            models.FieldCondition(key="is_slow", match=models.MatchValue(value=True))
        ]
    )

    try:
        hits = client.search(
            collection_name=config.COLLECTION_NAME,
            query_vector=vector,
            query_filter=slow_filter,
            limit=actual_limit,
            with_payload=True,
        )
    except Exception as exc:
        return f"Qdrant error during anomaly_search: {exc}"

    if not hits:
        return "No anomalous calls found matching the query."

    by_trace: dict[str, list[dict]] = defaultdict(list)
    for hit in hits:
        p = _payload(hit)
        tid = p.get("traceid", "unknown")
        by_trace[tid].append(
            {
                "um": p.get("um"),
                "dm": p.get("dm"),
                "rt": p.get("rt"),
                "rpc_id": p.get("rpc_id"),
                "score": hit.score,
            }
        )

    lines: list[str] = ["ANOMALOUS TRACES (is_slow=true, grouped by traceid)", "=" * 52]
    for tid, calls in by_trace.items():
        max_rt = max(c["rt"] or 0 for c in calls)
        lines.append(f"\ntraceid={tid}  ({len(calls)} slow calls, max rt={max_rt}ms)")
        for c in sorted(calls, key=lambda x: x.get("rpc_id") or ""):
            lines.append(f"  rpc_id={c['rpc_id']} | {c['um']} → {c['dm']} | rt={c['rt']}ms")

    return "\n".join(lines)


@tool
def trace_search(traceid: str) -> str:
    """Fetch all RPC calls in a distributed trace by exact traceid match.

    Uses Qdrant scroll (not ANN search) to retrieve every call in the trace,
    then reconstructs the call path ordered by rpc_id.
    """
    client = _get_client()

    trace_filter = models.Filter(
        must=[
            models.FieldCondition(key="traceid", match=models.MatchValue(value=traceid))
        ]
    )

    try:
        results, _ = client.scroll(
            collection_name=config.COLLECTION_NAME,
            scroll_filter=trace_filter,
            limit=50,
            with_payload=True,
            with_vectors=False,
        )
    except Exception as exc:
        return f"Qdrant error during trace_search: {exc}"

    if not results:
        return f"No calls found for traceid={traceid}."

    calls = []
    for point in results:
        p = point.payload or {}
        calls.append(
            {
                "rpc_id": p.get("rpc_id", ""),
                "um": p.get("um"),
                "dm": p.get("dm"),
                "rt": p.get("rt"),
                "is_slow": p.get("is_slow", False),
                "interface": p.get("interface"),
            }
        )

    calls.sort(key=lambda x: x["rpc_id"])

    lines: list[str] = [f"TRACE RECONSTRUCTION: {traceid}", "=" * 50]
    for c in calls:
        slow_tag = " [SLOW]" if c["is_slow"] else ""
        lines.append(
            f"  [{c['rpc_id']}] {c['um']} → {c['dm']} "
            f"| rt={c['rt']}ms | iface={c['interface']}{slow_tag}"
        )

    return "\n".join(lines)
