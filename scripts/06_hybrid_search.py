import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone
from rank_bm25 import BM25Okapi

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset_config import get_dataset


load_dotenv()

MODEL_NAME = "allenai/specter2_base"
TOP_K = 5
RETRIEVAL_K = 10  # ширший пул для RRF (TASK рекомендує top-10)
RRF_K = 60


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Гібридний пошук BM25 + Pinecone + RRF")
    parser.add_argument(
        "--dataset",
        choices=["sequential", "random"],
        default="sequential",
        help="sequential — arxiv-papers; random — arxiv-papers-random",
    )
    return parser.parse_args()


def require_api_key() -> str:
    api = os.environ.get("PINECONE_API_KEY")
    if not api:
        raise RuntimeError("PINECONE_API_KEY not set in environment or .env")
    return api


def build_bm25(df: pd.DataFrame) -> Tuple[BM25Okapi, List[List[str]]]:
    corpus_texts = (df["title"].fillna("") + " " + df["abstract"].fillna("")).tolist()
    tokenized = [t.split() for t in corpus_texts]
    return BM25Okapi(tokenized), tokenized


def bm25_search(bm25: BM25Okapi, query: str, top_k: int) -> List[Tuple[int, float]]:
    scores = bm25.get_scores(query.split())
    top_idx = np.argsort(scores)[::-1][:top_k]
    return [(int(i), float(scores[i])) for i in top_idx]


def encode_query(model: SentenceTransformer, q: str) -> List[float]:
    return model.encode([q], normalize_embeddings=True)[0].tolist()


def vector_search(pc_index, vector: List[float], top_k: int) -> List[Tuple[int, float]]:
    resp = pc_index.query(vector=vector, top_k=top_k, include_metadata=True)
    matches = resp.get("matches", []) if isinstance(resp, dict) else getattr(resp, "matches", [])
    results: List[Tuple[int, float]] = []
    for m in matches:
        vid = m.get("id") or m.get("_id") or m.get("name")
        score = float(m.get("score", 0.0))
        try:
            if isinstance(vid, str) and vid.startswith("paper_"):
                idx = int(vid.split("paper_")[1].split("_")[0])
            else:
                idx = int(vid)
        except Exception:
            continue
        results.append((idx, score))
    return results


def rrf_fusion(list_of_ranked: List[List[int]], k: int = RRF_K) -> Dict[int, float]:
    scores: Dict[int, float] = {}
    for ranking in list_of_ranked:
        for rank, doc in enumerate(ranking, start=1):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + rank)
    return scores


def print_results(title: str, results: List[Tuple[int, float]], df: pd.DataFrame) -> None:
    print("\n" + "-" * 80)
    print(title)
    print("-" * 80)
    for i, (idx, score) in enumerate(results[:TOP_K], start=1):
        row = df.iloc[idx]
        print(f"{i}. score={score:.4f} | id={row['id']} | title={row['title'][:120]} | year={row.get('year')}")


def main() -> None:
    args = parse_args()
    cfg = get_dataset(args.dataset)  # type: ignore[arg-type]

    print(f"Dataset: {cfg.name} — {cfg.description}")
    print(f"  parquet: {cfg.parquet}")
    print(f"  index:   {cfg.index_name}")

    api = require_api_key()
    pc = Pinecone(api_key=api)
    index = pc.Index(cfg.index_name)

    df = pd.read_parquet(cfg.parquet).reset_index(drop=True)
    if "year" in df.columns:
        print(f"Роки у корпусі: min={df['year'].min()}, max={df['year'].max()}")

    bm25, _tokenized = build_bm25(df)
    model = SentenceTransformer(MODEL_NAME)

    queries = [
        "BERT fine-tuning",
        "Yann LeCun convolutional networks",
        "making computers understand human emotions from text",
    ]

    for q in queries:
        print("\n" + "=" * 100)
        print(f"Query: {q}")

        bm25_res = bm25_search(bm25, q, top_k=RETRIEVAL_K)
        print_results("BM25 top-5:", bm25_res, df)

        qvec = encode_query(model, q)
        vec_res = vector_search(index, qvec, top_k=RETRIEVAL_K)
        print_results("Vector (Pinecone) top-5:", vec_res, df)

        bm25_ranked = [int(idx) for idx, _ in bm25_res]
        vec_ranked = [int(idx) for idx, _ in vec_res]
        fused_scores = rrf_fusion([bm25_ranked, vec_ranked], k=RRF_K)
        fused_sorted = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)
        fused_list = [(int(idx), float(score)) for idx, score in fused_sorted]
        print_results("Hybrid RRF top-5:", fused_list, df)


if __name__ == "__main__":
    main()
