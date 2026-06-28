"""
One-shot script to restore the Cascade Qdrant snapshot.

Skips restore if the collection already has the expected 4,146,010 points.

The snapshot must be accessible inside the Qdrant Docker container at:
  /qdrant/snapshots/cascade-2180253946253082-2026-06-23-10-30-54.snapshot

Docker run (storage on native Linux filesystem to avoid NTFS issues):
  docker run -d --name qdrant \
    -p 6333:6333 -p 6334:6334 \
    --memory="4g" \
    -e QDRANT__STORAGE__ON_DISK_PAYLOAD=true \
    -v /home/$USER/qdrant_storage:/qdrant/storage \
    -v /mnt/c/AI_Projects/Cascade_/embbeding_snap:/qdrant/snapshots \
    qdrant/qdrant:v1.15.3

Run once from WSL with the venv activated:
  python restore.py
"""

import time
from qdrant_client import QdrantClient

import config

EXPECTED_POINTS = 4_146_010
SNAPSHOT_LOCATION = (
    "file:///qdrant/snapshots/cascade-2180253946253082-2026-06-23-10-30-54.snapshot"
)

client = QdrantClient(
    host=config.QDRANT_HOST,
    port=config.QDRANT_PORT,
    timeout=30,
    check_compatibility=False,
)

# Skip if already loaded
if client.collection_exists(config.COLLECTION_NAME):
    count = client.count(collection_name=config.COLLECTION_NAME).count
    if count == EXPECTED_POINTS:
        print(f"Collection already loaded: {count} points. Skipping restore.")
        raise SystemExit(0)
    else:
        print(f"Collection exists but has {count} points (expected {EXPECTED_POINTS}). Re-restoring...")
        client.delete_collection(config.COLLECTION_NAME)
        time.sleep(2)

# Trigger recovery — returns immediately (202 Accepted)
client.recover_snapshot(
    collection_name=config.COLLECTION_NAME,
    location=SNAPSHOT_LOCATION,
    wait=False,
)

print("Recovery triggered — polling until collection is Green (this takes several minutes) …")
while True:
    try:
        info = client.get_collection(config.COLLECTION_NAME)
        status = str(info.status)
        count = client.count(collection_name=config.COLLECTION_NAME).count
        print(f"  status={status}  points={count:,}")
        if "green" in status.lower():
            break
    except Exception as exc:
        print(f"  (waiting — {exc})")
    time.sleep(15)

final_count = client.count(collection_name=config.COLLECTION_NAME).count
print(f"\npoints restored: {final_count:,}")
if final_count != EXPECTED_POINTS:
    print(f"WARNING: expected {EXPECTED_POINTS:,} points but got {final_count:,}")
