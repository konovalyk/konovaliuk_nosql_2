import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset_config import get_dataset


OUTPUT_DIR = "embeddings"
MODEL_NAME = "allenai/specter2_base"
BATCH_SIZE = 64


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Генерація embeddings для arXiv вибірки")
    parser.add_argument(
        "--dataset",
        choices=["sequential", "random"],
        default="sequential",
        help="sequential — за завданням; random — додатковий експеримент",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = get_dataset(args.dataset)  # type: ignore[arg-type]
    output_file = cfg.embeddings

    print(f"Dataset: {cfg.name} — {cfg.description}")
    print(f"  parquet:    {cfg.parquet}")
    print(f"  embeddings: {output_file}")

    df = pd.read_parquet(cfg.parquet)

    texts = (
        df["title"].fillna("").astype(str).str.strip()
        + " [SEP] "
        + df["abstract"].fillna("").astype(str).str.strip()
    ).tolist()

    model = SentenceTransformer(MODEL_NAME)
    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,
    )

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    np.save(output_file, embeddings)

    first_norm = float(np.linalg.norm(embeddings[0])) if len(embeddings) else 0.0

    print(f"Оброблено текстів: {len(texts)}")
    print(f"Розмірність ембеддингів: {embeddings.shape[1] if len(embeddings) else 0}")
    print(f"Норма першого ембеддингу: {first_norm:.6f}")
    print(f"Ембеддинги збережено у: {output_file}")


if __name__ == "__main__":
    main()
