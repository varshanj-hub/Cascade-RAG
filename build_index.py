"""
CASCADE — Embedding + Qdrant Indexing
Diversity-sampled chunks → bge-small embeddings → Qdrant collection → Snapshot

Pipeline:
  1. Load chunks Parquet (output of etl.py)
  2. Embed in 10K batches using BAAI/bge-small-en-v1.5 on GPU
  3. Upsert to Qdrant with full metadata payload
  4. Create snapshot for transfer to serving device

Run AFTER etl.py. Requires Qdrant running in Docker on localhost:6333.

Docker command:
  docker run -d --name qdrant -p 6333:6333 -p 6334:6334 \
    -v /home/<user>/cascade/qdrant_storage:/qdrant/storage \
    -v /home/<user>/cascade/qdrant_snapshots:/qdrant/snapshots \
    qdrant/qdrant

Author: CASCADE Project
"""

import glob
import pandas as pd
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct

# ── 1. Load Chunks ────────────────────────────────────────────────────────────
files = glob.glob("out/chunks/*.parquet")
df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
df = df.reset_index(drop=True)
print(f"total chunks to embed: {len(df)}")

# ── 2. Setup Qdrant BEFORE embedding ─────────────────────────────────────────
# Create collection first so we can write incrementally.
# This ensures data persists to disk as we go — not all at once at the end.
client = QdrantClient(host="localhost", port=6333, timeout=300)

if client.collection_exists("cascade"):
    client.delete_collection("cascade")

client.create_collection(
    collection_name="cascade",
    vectors_config=VectorParams(size=384, distance=Distance.COSINE))

# ── 3. Embed + Upsert in 10K chunks ──────────────────────────────────────────
# Never hold all 4.1M vectors in memory at once.
# Each 10K chunk is embedded → upserted → memory freed before next chunk.
# GPU (cuda) is used automatically if available, falls back to CPU.
model = SentenceTransformer("BAAI/bge-small-en-v1.5")
print("embedding and indexing started...")

CHUNK_SIZE = 10000
total = len(df)

for start in range(0, total, CHUNK_SIZE):
    end = min(start + CHUNK_SIZE, total)
    batch_df = df.iloc[start:end].reset_index(drop=True)

    # Embed this batch
    vectors = model.encode(
        batch_df["chunk"].tolist(),
        batch_size=512,
        show_progress_bar=False,
        normalize_embeddings=True,
        device="cuda"   # remove this line if no GPU available
    )

    # Build Qdrant points with full metadata payload
    points = [
        PointStruct(
            id=start + i,
            vector=vectors[i].tolist(),
            payload={
                "um":            str(batch_df.loc[i, "um"]),
                "dm":            str(batch_df.loc[i, "dm"]),
                "rpctype":       str(batch_df.loc[i, "rpctype"]),
                "interface":     str(batch_df.loc[i, "interface"]),
                "rt":            float(batch_df.loc[i, "rt"]),
                "traceid":       str(batch_df.loc[i, "traceid"]),
                "rpc_id":        str(batch_df.loc[i, "rpc_id"]),
                "parent_rpc_id": str(batch_df.loc[i, "parent_rpc_id"])
                                 if batch_df.loc[i, "parent_rpc_id"] is not None else "",
                "is_slow":       bool(batch_df.loc[i, "is_slow"]),
            })
        for i in range(len(batch_df))
    ]

    # Upsert in sub-batches of 1000 (Qdrant payload size limit)
    for j in range(0, len(points), 1000):
        client.upsert(collection_name="cascade", points=points[j:j + 1000])

    print(f"processed {end}/{total} ({round(end / total * 100)}%)")

print(f"indexed points: {client.count(collection_name='cascade').count}")

# ── 4. Create Snapshot ────────────────────────────────────────────────────────
# The snapshot is the single file you copy to the serving device.
# It contains the full collection: vectors + payloads + HNSW index.
snap = client.create_snapshot(collection_name="cascade")
print(f"snapshot file: {snap.name}")
print("Done. Copy the snapshot file to your serving device to restore.")
