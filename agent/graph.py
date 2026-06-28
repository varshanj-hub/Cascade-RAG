"""LangGraph state machine for the CASCADE RAG agent.

Flow:
  START → intent_router → (blast_radius | root_cause | anomaly_search | generate_answer)
        → generate_answer → self_rag_critic
        → pass: END
        → fail + iterations < max: back to retrieval node
        → fail + iterations >= max: END
"""

from langgraph.graph import END, START, StateGraph

import config
from agent.nodes import (
    CascadeState,
    anomaly_search_node,
    blast_radius_node,
    generate_answer_node,
    intent_router_node,
    root_cause_node,
    self_rag_critic_node,
)

# Node name constants — single source of truth to avoid typo bugs
_INTENT_ROUTER = "intent_router"
_BLAST_RADIUS = "blast_radius"
_ROOT_CAUSE = "root_cause"
_ANOMALY_SEARCH = "anomaly_search"
_GENERATE_ANSWER = "generate_answer"
_SELF_RAG_CRITIC = "self_rag_critic"


def route_by_intent(state: CascadeState) -> str:
    """Route to the correct retrieval node (or straight to generation) by intent."""
    intent = state.get("intent", "general")
    if intent == "blast_radius":
        return _BLAST_RADIUS
    if intent == "root_cause":
        return _ROOT_CAUSE
    if intent == "anomaly_search":
        return _ANOMALY_SEARCH
    return _GENERATE_ANSWER  # "general" — no retrieval needed


def route_by_verdict(state: CascadeState) -> str:
    """After self-RAG critique, decide whether to loop or terminate.

    Reads max_iterations from state if provided, otherwise falls back to config.
    """
    verdict = state.get("critic_verdict", "pass")
    iterations = state.get("iteration_count", 0)
    max_iter = state.get("max_iterations") or config.SELF_RAG_MAX_ITERATIONS

    if verdict == "pass" or iterations >= max_iter:
        return "end"

    # Route back to the correct retrieval node so it can re-fetch with refined_query
    intent = state.get("intent", "general")
    if intent == "blast_radius":
        return _BLAST_RADIUS
    if intent == "root_cause":
        return _ROOT_CAUSE
    if intent == "anomaly_search":
        return _ANOMALY_SEARCH
    return "end"  # general intent has no retrieval node to loop back to


# ---------------------------------------------------------------------------
# Build graph
# ---------------------------------------------------------------------------

_graph = StateGraph(CascadeState)

_graph.add_node(_INTENT_ROUTER, intent_router_node)
_graph.add_node(_BLAST_RADIUS, blast_radius_node)
_graph.add_node(_ROOT_CAUSE, root_cause_node)
_graph.add_node(_ANOMALY_SEARCH, anomaly_search_node)
_graph.add_node(_GENERATE_ANSWER, generate_answer_node)
_graph.add_node(_SELF_RAG_CRITIC, self_rag_critic_node)

_graph.add_edge(START, _INTENT_ROUTER)

_graph.add_conditional_edges(
    _INTENT_ROUTER,
    route_by_intent,
    {
        _BLAST_RADIUS: _BLAST_RADIUS,
        _ROOT_CAUSE: _ROOT_CAUSE,
        _ANOMALY_SEARCH: _ANOMALY_SEARCH,
        _GENERATE_ANSWER: _GENERATE_ANSWER,
    },
)

# Retrieval nodes all feed into answer generation
_graph.add_edge(_BLAST_RADIUS, _GENERATE_ANSWER)
_graph.add_edge(_ROOT_CAUSE, _GENERATE_ANSWER)
_graph.add_edge(_ANOMALY_SEARCH, _GENERATE_ANSWER)

_graph.add_edge(_GENERATE_ANSWER, _SELF_RAG_CRITIC)

_graph.add_conditional_edges(
    _SELF_RAG_CRITIC,
    route_by_verdict,
    {
        "end": END,
        _BLAST_RADIUS: _BLAST_RADIUS,
        _ROOT_CAUSE: _ROOT_CAUSE,
        _ANOMALY_SEARCH: _ANOMALY_SEARCH,
    },
)

# Public compiled graph — import this in verify scripts and other entry points
cascade_graph = _graph.compile()


def invoke_graph(
    query: str,
    max_iterations: int | None = None,
    max_results: int | None = None,
) -> dict:
    """Wrapper around cascade_graph.invoke() with per-request config overrides.

    Falls back to config.py values when max_iterations or max_results are None.
    """
    initial = CascadeState(
        query=query,
        intent="",
        retrieved_context="",
        answer="",
        critic_verdict="",
        critic_reason="",
        refined_query="",
        iteration_count=0,
        retrieval_time_ms=0.0,
        generation_time_ms=0.0,
        max_results=max_results or 0,
        max_iterations=max_iterations or 0,
    )
    return cascade_graph.invoke(initial)
