#!/usr/bin/env python
"""Test script: compare local embeddings ranking with Pinecone index.

Usage:
  python scripts/test_compare_embeddings.py --query "your query" --top_k 5

Prints: index stats, local top-K indices, Pinecone top-K ids+metadata, and differences.
"""
import os
import sys
import argparse

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone

load_dotenv()


EMBED_PATH = "embeddings/embeddings.npy"
PARQUET_PATH = "data/arxiv_subset.parquet"
INDEX_NAME = "arxiv-papers"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", type=str, default="teaching machines to recognize objects in pictures")
    parser.add_argument("--top_k", type=int, default=5)
    args = parser.parse_args()

    if not os.path.exists(EMBED_PATH):
        print(f"ERROR: embeddings file not found: {EMBED_PATH}")
        sys.exit(1)
    if not os.path.exists(PARQUET_PATH):
        print(f"ERROR: parquet file not found: {PARQUET_PATH}")
        sys.exit(1)

    print("Loading local data...")
    emb = np.load(EMBED_PATH)
    df = pd.read_parquet(PARQUET_PATH).reset_index(drop=True)
    if emb.shape[0] != len(df):
        print(f"WARNING: embeddings rows ({emb.shape[0]}) != dataframe rows ({len(df)})")

    print(f"Embeddings shape: {emb.shape}")

    print("Loading model and encoding query...")
    model = SentenceTransformer("allenai/specter2_base")
    qe = model.encode(args.query, normalize_embeddings=True)

    # local ranking
    local_scores = emb.dot(qe)
    local_top = np.argsort(local_scores)[::-1][: args.top_k]
    print(f"\nLocal top-{args.top_k} indices: {list(local_top)}")
    print(f"Local scores: {[float(local_scores[i]) for i in local_top]}\n")

    # Pinecone
    api_key = os.environ.get("PINECONE_API_KEY")
    if not api_key:
        print("PINECONE_API_KEY not set in environment; skipping Pinecone checks.")
        return

    pc = Pinecone(api_key=api_key)
    print("Pinecone indexes:", [i.name for i in pc.list_indexes()])
    if INDEX_NAME not in [i.name for i in pc.list_indexes()]:
        print(f"Index '{INDEX_NAME}' not found in Pinecone. Create or load data first.")
        return

    index = pc.Index(INDEX_NAME)
    print("Index stats:")
    try:
        stats = index.describe_index_stats()
        print(stats)
    except Exception as e:
        print("Failed to describe index stats:", e)

    print(f"\nQuerying Pinecone top-{args.top_k}...")
    res = index.query(vector=qe.tolist(), top_k=args.top_k, include_metadata=True)
    matches = res.get("matches", [])
    pine_ids = []
    for m in matches:
        pid = m.get("id")
        score = m.get("score")
        md = m.get("metadata", {})
        print(f"Pinecone id={pid} score={score} metadata_keys={list(md.keys())}")
        pine_ids.append(pid)

    # Try to map pine ids to dataframe indices if format is paper_<idx>
    mapped = []
    for pid in pine_ids:
        if pid and pid.startswith("paper_"):
            try:
                mapped.append(int(pid.split("_", 1)[1]))
            except Exception:
                mapped.append(None)
        else:
            mapped.append(None)
    print(f"Mapped pine ids to indices: {mapped}")

    # Compare
    local_set = set(local_top.tolist())
    pine_set = set([m for m in mapped if m is not None])
    print(f"\nIntersection size: {len(local_set & pine_set)} / {args.top_k}")
    if local_set != pine_set:
        print("Differences: ")
        print(" In local not in pine:", sorted(local_set - pine_set))
        print(" In pine not in local:", sorted(pine_set - local_set))
    else:
        print("Local and Pinecone top-K match exactly.")


if __name__ == "__main__":
    main()
