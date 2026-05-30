import os
from typing import Iterable, List

import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer


load_dotenv()

MODEL_NAME = "allenai/specter2_base"
FIXED_INDEX_NAME = "arxiv-chunks-fixed"
SEMANTIC_INDEX_NAME = "arxiv-chunks-semantic"
TOP_K = 5

TEST_QUERIES = [
    "BERT fine-tuning",
    "Yann LeCun convolutional networks",
    "making computers understand human emotions from text",
]


def require_api_key() -> str:
    api_key = os.environ.get("PINECONE_API_KEY")
    if not api_key:
        raise RuntimeError("PINECONE_API_KEY is not set in environment or .env")
    return api_key


def encode_query(model: SentenceTransformer, query: str) -> List[float]:
    embedding = model.encode([query], normalize_embeddings=True)[0]
    return embedding.tolist()


def snippet(text: str, max_len: int = 220) -> str:
    text = " ".join(str(text).split())
    if len(text) <= max_len:
        return text
    return text[: max_len - 3].rstrip() + "..."


def format_result_item(item: dict) -> str:
    metadata = item.get("metadata", {}) or {}
    title = metadata.get("title", "<no title>")
    arxiv_id = metadata.get("arxiv_id", "<no arxiv_id>")
    year = metadata.get("year", "?")
    category = metadata.get("category", "?")
    chunk_index = metadata.get("chunk_index", "?")
    chunk_text = metadata.get("chunk_text", "")
    score = item.get("score", 0.0)
    return (
        f"score={score:.4f} | id={arxiv_id} | year={year} | category={category} | "
        f"chunk={chunk_index} | title={title}\n"
        f"  {snippet(chunk_text)}"
    )


def search_index(index, vector: List[float], top_k: int = TOP_K) -> List[dict]:
    response = index.query(vector=vector, top_k=top_k, include_metadata=True)
    matches = response.get("matches", []) if isinstance(response, dict) else getattr(response, "matches", [])
    return matches


def print_results_for_query(query: str, fixed_matches: Iterable[dict], semantic_matches: Iterable[dict]) -> None:
    print("\n" + "=" * 90)
    print(f"Query: {query}")
    print("=" * 90)

    print("\n[Fixed-size chunks]")
    for i, item in enumerate(fixed_matches, start=1):
        print(f"{i}. {format_result_item(item)}")

    print("\n[Semantic chunks]")
    for i, item in enumerate(semantic_matches, start=1):
        print(f"{i}. {format_result_item(item)}")


def main() -> None:
    api_key = require_api_key()
    pc = Pinecone(api_key=api_key)
    model = SentenceTransformer(MODEL_NAME)

    fixed_index = pc.Index(FIXED_INDEX_NAME)
    semantic_index = pc.Index(SEMANTIC_INDEX_NAME)

    for query in TEST_QUERIES:
        vector = encode_query(model, query)
        fixed_matches = search_index(fixed_index, vector, top_k=TOP_K)
        semantic_matches = search_index(semantic_index, vector, top_k=TOP_K)
        print_results_for_query(query, fixed_matches, semantic_matches)


if __name__ == "__main__":
    main()
