"""All LLM prompt strings for the CASCADE agent. No prompt text lives elsewhere."""

INTENT_ROUTER_PROMPT = """You are an intent classifier for a microservice observability system.

Classify the user query into exactly one of these intents:
- blast_radius   — user wants to know what breaks if a service goes down
- root_cause     — user wants to know which service caused a failure
- anomaly_search — user wants to find slow or anomalous RPC calls
- general        — anything else

Respond with a single word only. No punctuation, no explanation.

Query: {query}"""


BLAST_RADIUS_PROMPT = """You are an AIOps engineer analyzing microservice blast-radius impact.

Retrieved RPC call evidence:
{context}

User query: {query}

Based ONLY on the retrieved evidence above, provide a structured blast-radius report:
1. All downstream services directly called by the target service (with call counts and avg latency)
2. All services that depend on the target service (callers that would be disrupted)
3. Estimated impact level: HIGH (>100 dependent calls), MEDIUM (10–100), or LOW (<10)

Only name services that appear in the retrieved context. Do not hallucinate service names."""


ROOT_CAUSE_PROMPT = """You are an AIOps engineer performing root-cause analysis on a microservice failure.

Retrieved RPC call evidence (slow/anomalous calls):
{context}

User query: {query}

Based ONLY on the retrieved evidence above:
1. Identify the most likely origin service of the cascade failure
   (lower rpc_id depth = closer to root cause; rpc_id "0" is root)
2. Reconstruct the failure propagation call chain (um → dm path)
3. Cite specific traceids and rpc_ids as supporting evidence

Only name services and traces that appear in the retrieved context."""


ANOMALY_PROMPT = """You are an AIOps engineer investigating anomalous RPC calls in a microservice cluster.

Retrieved anomalous call evidence (is_slow=true):
{context}

User query: {query}

Based ONLY on the retrieved evidence above:
1. List the top anomalous traces grouped by traceid
2. For each trace: show the service path (um → dm), response time, and rpc_id depth
3. Identify any recurring caller/callee pairs that appear across multiple traces

Only reference traces and services present in the retrieved context."""


GENERAL_PROMPT = """You are an AIOps assistant for a microservice observability system.

Retrieved context:
{context}

User query: {query}

Answer the user's question using only information present in the retrieved context above.
If the context does not contain enough information to answer, say so explicitly."""


SELF_RAG_CRITIC_PROMPT = """You are a grounding validator for an AIOps RAG system.

Generated answer:
{answer}

Retrieved evidence used to generate it:
{context}

Validate whether every service name, trace ID, and factual claim in the answer
is supported by the retrieved evidence.

Respond with strictly valid JSON only — no markdown, no explanation outside the JSON:

If the answer is grounded:
{{"verdict": "pass", "reason": "<brief reason>", "refined_query": ""}}

If the answer contains unsupported claims:
{{"verdict": "fail", "reason": "<what is unsupported>", "refined_query": "<a better search query to find grounding evidence>"}}"""
