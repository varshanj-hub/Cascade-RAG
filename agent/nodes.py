"""LangGraph node functions for the CASCADE agent.

Each node is a pure function: receives the full CascadeState and returns
a dict of updated fields only.
"""

import json
import re
import time
from typing import TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

import config
from agent.prompts import (
    ANOMALY_PROMPT,
    BLAST_RADIUS_PROMPT,
    GENERAL_PROMPT,
    INTENT_ROUTER_PROMPT,
    ROOT_CAUSE_PROMPT,
    SELF_RAG_CRITIC_PROMPT,
)
from agent.tools import (
    _call_with_backoff,
    anomaly_search,
    blast_radius_search,
    root_cause_search,
)

# LLM loaded once at module level
_llm: ChatGroq = ChatGroq(
    api_key=config.GROQ_API_KEY,
    model=config.LLM_MODEL,
)

_VALID_INTENTS = {"blast_radius", "root_cause", "anomaly_search", "general"}

_INTENT_TO_PROMPT = {
    "blast_radius": BLAST_RADIUS_PROMPT,
    "root_cause": ROOT_CAUSE_PROMPT,
    "anomaly_search": ANOMALY_PROMPT,
    "general": GENERAL_PROMPT,
}


class CascadeState(TypedDict):
    """Full state object passed between LangGraph nodes."""

    query: str
    intent: str
    retrieved_context: str
    answer: str
    critic_verdict: str
    critic_reason: str
    refined_query: str
    iteration_count: int
    retrieval_time_ms: float
    generation_time_ms: float
    max_results: int
    max_iterations: int


def _call_llm(system: str, user: str) -> str:
    """Invoke the Groq LLM with exponential backoff on 429 rate limit errors."""
    messages = [SystemMessage(content=system), HumanMessage(content=user)]
    response = _call_with_backoff(_llm.invoke, messages)
    return response.content.strip()


def _extract_service_name(query: str) -> str:
    """Pull the first MS_\\d+ token from *query*; fall back to the full query."""
    match = re.search(r"MS_\d+", query)
    return match.group() if match else query


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------


def intent_router_node(state: CascadeState) -> dict:
    """Classify the user query into one of four intents via the Groq LLM."""
    prompt = INTENT_ROUTER_PROMPT.format(query=state["query"])
    raw = _call_llm(system=prompt, user=state["query"])
    intent = raw.lower().strip().split()[0] if raw else "general"
    if intent not in _VALID_INTENTS:
        intent = "general"
    return {"intent": intent}


def blast_radius_node(state: CascadeState) -> dict:
    """Retrieve blast-radius evidence for the service named in the query."""
    start = time.time()
    service_name = _extract_service_name(state["query"])
    limit = state.get("max_results") or config.MAX_RETRIEVAL_RESULTS
    result = blast_radius_search.invoke({"service_name": service_name, "limit": limit})
    return {"retrieved_context": result, "retrieval_time_ms": (time.time() - start) * 1000}


def root_cause_node(state: CascadeState) -> dict:
    """Retrieve slow-call evidence for root-cause analysis.

    Uses refined_query if the critic loop has produced one; otherwise the
    original query.
    """
    start = time.time()
    active_query = state.get("refined_query") or state["query"]
    limit = state.get("max_results") or config.MAX_RETRIEVAL_RESULTS
    result = root_cause_search.invoke({"query": active_query, "limit": limit})
    return {"retrieved_context": result, "retrieval_time_ms": (time.time() - start) * 1000}


def anomaly_search_node(state: CascadeState) -> dict:
    """Retrieve anomalous (slow) RPC calls matching the query."""
    start = time.time()
    limit = state.get("max_results") or config.MAX_RETRIEVAL_RESULTS
    result = anomaly_search.invoke({"query": state["query"], "limit": limit})
    return {"retrieved_context": result, "retrieval_time_ms": (time.time() - start) * 1000}


def generate_answer_node(state: CascadeState) -> dict:
    """Generate the final answer from retrieved context using the intent prompt."""
    start = time.time()
    intent = state.get("intent", "general")
    prompt_template = _INTENT_TO_PROMPT.get(intent, GENERAL_PROMPT)
    prompt = prompt_template.format(
        context=state.get("retrieved_context", ""),
        query=state["query"],
    )
    answer = _call_llm(system=prompt, user=state["query"])
    return {"answer": answer, "generation_time_ms": (time.time() - start) * 1000}


def self_rag_critic_node(state: CascadeState) -> dict:
    """Validate the generated answer against the retrieved evidence.

    Increments iteration_count and parses a JSON verdict from the LLM.
    Handles malformed JSON gracefully by defaulting to pass after max iterations.
    """
    prompt = SELF_RAG_CRITIC_PROMPT.format(
        answer=state.get("answer", ""),
        context=state.get("retrieved_context", ""),
    )
    raw = _call_llm(system=prompt, user="Validate now.")
    iteration_count = state.get("iteration_count", 0) + 1

    # Strip optional markdown fences before parsing
    cleaned = re.sub(r"```(?:json)?", "", raw).strip().rstrip("`").strip()

    try:
        parsed = json.loads(cleaned)
        verdict = parsed.get("verdict", "pass")
        reason = parsed.get("reason", "")
        refined_query = parsed.get("refined_query", "")
        if verdict not in ("pass", "fail"):
            verdict = "pass"
    except (json.JSONDecodeError, ValueError):
        # Malformed output — treat as pass to avoid infinite loops
        verdict = "pass"
        reason = f"Could not parse critic JSON: {raw[:200]}"
        refined_query = ""

    return {
        "critic_verdict": verdict,
        "critic_reason": reason,
        "refined_query": refined_query,
        "iteration_count": iteration_count,
    }
