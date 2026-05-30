import os
from datetime import datetime

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer


load_dotenv()

INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"
TOP_K = 5

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index(INDEX_NAME)
model = SentenceTransformer(MODEL_NAME)
df = pd.read_parquet("data/arxiv_subset.parquet")


def encode_query(query: str) -> np.ndarray:
    """Encode a query string into an embedding."""
    embedding = model.encode(query, normalize_embeddings=True)
    return embedding


def print_result(idx: int, row: dict, score: float = None) -> None:
    """Pretty-print a search result."""
    title = row.get("title", "N/A")
    category = row.get("category", "N/A")
    year = row.get("year", "N/A")
    abstract = row.get("abstract", "")[:200] + "..."
    
    if score is not None:
        print(f"\n{idx + 1}. [{score:.4f}] {title}")
    else:
        print(f"\n{idx + 1}. {title}")
    print(f"   Category: {category}, Year: {year}")
    print(f"   Abstract: {abstract}")


def semantic_search_clean() -> None:
    """Perform a clean semantic search."""
    print("\n" + "=" * 80)
    print("ЧИСТИЙ СЕМАНТИЧНИЙ ПОШУК")
    print("=" * 80)
    
    query = "teaching machines to recognize objects in pictures"
    print(f"\nЗапит: '{query}'")
    
    query_embedding = encode_query(query).tolist()
    results = index.query(vector=query_embedding, top_k=TOP_K, include_metadata=True)
    
    print(f"\nТоп-{TOP_K} результатів:")
    for idx, match in enumerate(results["matches"]):
        paper_id = int(match["id"].split("_")[1])
        row = df.iloc[paper_id]
        score = match["score"]
        print_result(idx, row, score)


def semantic_search_filtered() -> None:
    """Perform semantic search with filters."""
    print("\n" + "=" * 80)
    print("ПОШУК ІЗ ФІЛЬТРАЦІЄЮ")
    print("=" * 80)
    
    # Example A: reinforcement learning, last 5 years, cs.LG
    print("\n--- Приклад A: Reinforcement Learning, останні 5 років, категорія cs.LG ---")
    query_a = "reinforcement learning"
    query_embedding_a = encode_query(query_a).tolist()
    current_year = datetime.now().year
    min_year = current_year - 5
    
    results_a = index.query(
        vector=query_embedding_a,
        top_k=TOP_K,
        filter={
            "year": {"$gte": min_year},
            "category": {"$eq": "cs.LG"}
        },
        include_metadata=True
    )
    
    print(f"Знайдено статей: {len(results_a['matches'])}")
    for idx, match in enumerate(results_a["matches"]):
        paper_id = int(match["id"].split("_")[1])
        row = df.iloc[paper_id]
        score = match["score"]
        print_result(idx, row, score)
    
    # Example B: older papers, before 2015
    print("\n--- Приклад B: Статті до 2015 року, будь-яка категорія ---")
    query_b = "deep neural networks"
    query_embedding_b = encode_query(query_b).tolist()
    
    results_b = index.query(
        vector=query_embedding_b,
        top_k=TOP_K,
        filter={"year": {"$lt": 2015}},
        include_metadata=True
    )
    
    print(f"Знайдено статей: {len(results_b['matches'])}")
    for idx, match in enumerate(results_b["matches"]):
        paper_id = int(match["id"].split("_")[1])
        row = df.iloc[paper_id]
        score = match["score"]
        print_result(idx, row, score)
    
    print("\n** Відмінності: Перший пошук обмежений нещодавніми статтями по RL в ML,")
    print("   другий показує фундаментальні роботи по нейромережам від 15+ років тому.")


def local_metrics_comparison() -> None:
    """Compare different similarity metrics on local embeddings."""
    print("\n" + "=" * 80)
    print("ПОРІВНЯННЯ МЕТРИК СХОЖОСТІ НА ЛОКАЛЬНИХ ЕМБЕДДИНГАХ")
    print("=" * 80)
    
    query = "image classification with deep learning"
    print(f"\nЗапит: '{query}'")
    
    # Load all embeddings
    embeddings = np.load("embeddings/embeddings.npy")
    query_embedding = encode_query(query)
    
    # Cosine similarity
    print("\n--- Cosine Similarity (нормалізовані вектори) ---")
    cosine_scores = np.dot(embeddings, query_embedding)
    cosine_top_indices = np.argsort(cosine_scores)[::-1][:TOP_K]
    
    for idx, paper_idx in enumerate(cosine_top_indices):
        row = df.iloc[paper_idx]
        score = cosine_scores[paper_idx]
        print_result(idx, row, score)
    
    # Dot product
    print("\n--- Dot Product (еквівалентно cosine для нормалізованих векторів) ---")
    dot_scores = np.dot(embeddings, query_embedding)
    dot_top_indices = np.argsort(dot_scores)[::-1][:TOP_K]
    
    for idx, paper_idx in enumerate(dot_top_indices):
        row = df.iloc[paper_idx]
        score = dot_scores[paper_idx]
        print_result(idx, row, score)
    
    # L2 distance (smaller is better)
    print("\n--- L2 Distance (менше = краще) ---")
    l2_distances = np.linalg.norm(embeddings - query_embedding, axis=1)
    l2_top_indices = np.argsort(l2_distances)[:TOP_K]
    
    for idx, paper_idx in enumerate(l2_top_indices):
        row = df.iloc[paper_idx]
        distance = l2_distances[paper_idx]
        print_result(idx, row, distance)
    
    # Analysis
    print("\n--- Аналіз ---")
    print(f"Топ-5 для Cosine: {list(cosine_top_indices)}")
    print(f"Топ-5 для Dot Product: {list(dot_top_indices)}")
    print(f"Топ-5 для L2 Distance: {list(l2_top_indices)}")
    
    if np.array_equal(cosine_top_indices, dot_top_indices):
        print("\n✓ Cosine і Dot Product дають ОДНАКОВІ результати (як очікувалось).")
        print("  Для нормалізованих векторів: cosine(a,b) = dot(a,b) / (||a|| * ||b||) = dot(a,b)")
    else:
        print("\n✗ Результати відрізняються (неочікувано для нормалізованих векторів).")
    
    if np.array_equal(cosine_top_indices, l2_top_indices):
        print("\n✓ L2 Distance дає ОДНАКОВІ результати як Cosine для нормалізованих векторів.")
        print("  Для одиничних векторів: L2² = 2 - 2*cosine, тому ранжування еквівалентне.")
    else:
        print("\n✗ L2 Distance дає РІЗНІ результати.")
        print("  Хоча для одиничних векторів ранжування повинно збігатися математично.")


def main() -> None:
    """Run all search demonstrations."""
    print("\n" + "=" * 80)
    print("СИСТЕМА ПОШУКУ ПО ARXIV СТАТТЯХ")
    print("=" * 80)
    
    semantic_search_clean()
    semantic_search_filtered()
    local_metrics_comparison()
    
    print("\n" + "=" * 80)
    print("Пошук завершено.")
    print("=" * 80)


if __name__ == "__main__":
    main()
