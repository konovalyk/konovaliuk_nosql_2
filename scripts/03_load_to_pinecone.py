import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset_config import get_dataset


load_dotenv()

VECTOR_DIM = 768
BATCH_SIZE = 200   # Pinecone рекомендує батчі до 200 векторів


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Завантаження embeddings у Pinecone")
    parser.add_argument(
        "--dataset",
        choices=["sequential", "random"],
        default="sequential",
        help="sequential — arxiv-papers (за завданням); random — arxiv-papers-random",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = get_dataset(args.dataset)  # type: ignore[arg-type]

    print(f"Dataset: {cfg.name} — {cfg.description}")
    print(f"  parquet:    {cfg.parquet}")
    print(f"  embeddings: {cfg.embeddings}")
    print(f"  index:      {cfg.index_name}")

    if "PINECONE_API_KEY" not in os.environ:
        raise RuntimeError("PINECONE_API_KEY is not set in environment. Set it in your .env or environment.")
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

    existing = pc.list_indexes()
    existing_indexes = []
    for e in existing:
        try:
            existing_indexes.append(e.name)
        except Exception:
            existing_indexes.append(e)

    if cfg.index_name not in existing_indexes:
        print(f"Створюємо індекс {cfg.index_name}...")
        pc.create_index(
            name=cfg.index_name,
            dimension=VECTOR_DIM,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        print(f"Індекс {cfg.index_name} створено.")
    else:
        print(f"Індекс {cfg.index_name} вже існує.")

    index = pc.Index(cfg.index_name)

    print("\nЗавантажуємо дані...")
    df = pd.read_parquet(cfg.parquet)
    embeddings = np.load(cfg.embeddings)

    print(f"Завантажено записів: {len(df)}")
    print(f"Завантажено ембеддингів: {embeddings.shape}")
    if "year" in df.columns:
        print(f"Роки у вибірці: min={df['year'].min()}, max={df['year'].max()}")
        print(df["year"].value_counts().sort_index().tail(10))

    if embeddings.ndim != 2:
        raise ValueError(f"Очікується 2D масив ембеддингів, отримано shape={embeddings.shape}")
    if embeddings.shape[0] != len(df):
        raise ValueError(
            f"Кількість ембеддингів ({embeddings.shape[0]}) не відповідає кількості записів ({len(df)})."
            " Переконайтесь, що parquet і embeddings належать одній вибірці."
        )
    if embeddings.shape[1] != VECTOR_DIM:
        print(
            f"Увага: розмірність ембеддингів {embeddings.shape[1]} не дорівнює VECTOR_DIM={VECTOR_DIM}."
        )

    vectors_to_upload = []
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Завантаження в Pinecone"):
        vector_id = f"paper_{idx}"
        embedding = embeddings[idx].tolist()
        metadata = {
            "arxiv_id": str(row["id"]),
            "title": str(row["title"]),
            "abstract": str(row["abstract"])[:500],
            "authors": str(row["authors"])[:200],
            "year": int(row["year"]),
            "category": str(row["category"]),
        }
        vectors_to_upload.append((vector_id, embedding, metadata))

        if len(vectors_to_upload) >= BATCH_SIZE:
            index.upsert(vectors=vectors_to_upload)
            vectors_to_upload = []

    if vectors_to_upload:
        index.upsert(vectors=vectors_to_upload)

    stats = index.describe_index_stats()
    total_vectors = stats.total_vector_count
    print(f"\nЗавантажено векторів в індекс {cfg.index_name}: {total_vectors}")


if __name__ == "__main__":
    main()
