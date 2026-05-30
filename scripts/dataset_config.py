"""Шляхи до даних і Pinecone-індексів для двох вибірок arXiv.

sequential — перші 10 000 валідних записів з JSONL (за завданням, переважно 2007 р.).
random       — 10 000 записів через reservoir sampling (різні роки).

Використання:
  python scripts/03_load_to_pinecone.py --dataset sequential
  python scripts/03_load_to_pinecone.py --dataset random
  python scripts/06_hybrid_search.py --dataset random
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

DatasetName = Literal["sequential", "random"]


@dataclass(frozen=True)
class DatasetConfig:
    name: DatasetName
    parquet: str
    embeddings: str
    index_name: str
    description: str


DATASETS: dict[DatasetName, DatasetConfig] = {
    "sequential": DatasetConfig(
        name="sequential",
        parquet="data/arxiv_subset.parquet",
        embeddings="embeddings/embeddings.npy",
        index_name="arxiv-papers",
        description="Перші 10k записів з JSONL (основна вибірка за завданням)",
    ),
    "random": DatasetConfig(
        name="random",
        parquet="data/arxiv_subset_random.parquet",
        embeddings="embeddings/embeddings_random.npy",
        index_name="arxiv-papers-random",
        description="Reservoir sampling, seed=42 (додатковий експеримент)",
    ),
}


def get_dataset(name: DatasetName) -> DatasetConfig:
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset {name!r}. Choose: {list(DATASETS)}")
    return DATASETS[name]
