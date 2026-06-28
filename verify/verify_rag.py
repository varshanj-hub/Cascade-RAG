"""End-to-end verification of the CASCADE RAG pipeline.

Run from the project root with the venv activated:
    python verify/verify_rag.py

Prints a structured result dict for each test query.
"""

import json
import sys
import os

import psutil

# Ensure project root is on sys.path when running from verify/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

available_ram = psutil.virtual_memory().available / (1024 ** 3)
print(f"Available RAM: {available_ram:.1f} GB")
if available_ram < 1.5:
    print("WARNING: Less than 1.5 GB RAM available. Close other apps before running.")

from agent.graph import cascade_graph
from agent.nodes import CascadeState

TEST_QUERIES = [
    "What is the blast radius if MS_58845 goes down?",
    "Which service caused the cascade failure in trace T_2695776246?",
    "Find all anomalous calls in the cluster",
]


def _initial_state(query: str) -> CascadeState:
    """Build a zeroed-out initial state for a query."""
    return CascadeState(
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
        max_results=0,
        max_iterations=0,
    )


def _top3_summary(context: str) -> list[str]:
    """Extract the first three non-empty, non-header lines from retrieved context."""
    lines = [l for l in context.splitlines() if l.strip() and not l.startswith("=")]
    return lines[:3]


def run_query(query: str) -> dict:
    """Invoke the graph for *query* and return a structured result dict."""
    print(f"\n{'=' * 60}")
    print(f"QUERY: {query}")
    print("=" * 60)

    initial = _initial_state(query)
    final_state: CascadeState = cascade_graph.invoke(initial)

    top3 = _top3_summary(final_state.get("retrieved_context", ""))

    print(f"Intent:         {final_state.get('intent')}")
    print("Top-3 evidence:")
    for line in top3:
        print(f"  {line}")
    print(f"Answer:\n{final_state.get('answer')}")
    print(f"Critic verdict: {final_state.get('critic_verdict')}  — {final_state.get('critic_reason')}")
    print(f"Iterations:     {final_state.get('iteration_count')}")

    return {
        "query": query,
        "intent": final_state.get("intent"),
        "answer": final_state.get("answer"),
        "evidence": top3,
        "critic_verdict": final_state.get("critic_verdict"),
        "iterations": final_state.get("iteration_count"),
    }


if __name__ == "__main__":
    results = [run_query(q) for q in TEST_QUERIES]

    print("\n\n" + "=" * 60)
    print("STRUCTURED RESULTS")
    print("=" * 60)
    print(json.dumps(results, indent=2))
