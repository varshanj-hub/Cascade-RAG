"""
CASCADE — Chunk Quality Verification
Verifies that all generated chunks meet the expected word count constraints.
Expected: mean ~24 words, max ~25 words per chunk.
"""

import pandas as pd
import glob

# Load all chunk files
files = glob.glob("out/chunks/*.parquet")
df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)

# Word count analysis
df["word_count"] = df["chunk"].str.split().str.len()

print("=== Chunk Word Count Verification ===")
print(f"Total chunks:     {len(df):,}")
print(f"Min word count:   {df['word_count'].min()}")
print(f"Max word count:   {df['word_count'].max()}")
print(f"Mean word count:  {df['word_count'].mean():.2f}")
print(f"Median:           {df['word_count'].median()}")
print()

# Check if any chunk exceeds 25 words
over_limit = df[df["word_count"] > 25]
print(f"=== Chunks exceeding 25 words: {len(over_limit):,} ===")

if len(over_limit) == 0:
    print("✓ All chunks are within the 25-word limit.")
else:
    print(f"✗ {len(over_limit)} chunks exceed 25 words.")
    print("\nSample over-limit chunks:")
    print(over_limit[["chunk", "word_count"]].head(5).to_string())

print()
print("=== Word Count Distribution ===")
print(df["word_count"].value_counts().sort_index().to_string())

print()
print("=== Sample Chunks ===")
for i, row in df.sample(3, random_state=42).iterrows():
    print(f"[{row['word_count']} words] {row['chunk']}")
    print()
