import os
import re
import math
from typing import List

import numpy as np
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer


load_dotenv()

INPUT_PARQUET = "data/arxiv_subset.parquet"
MODEL_NAME = "allenai/specter2_base"
VECTOR_DIM = 768
FIXED_CHUNK_WORDS = 200
FIXED_OVERLAP = 50
SEMANTIC_MAX_WORDS = 200
TOP_N = 30
BATCH_SIZE = 200

PC_INDEX_FIXED = "arxiv-chunks-fixed"
PC_INDEX_SEMANTIC = "arxiv-chunks-semantic"


def split_sentences(text: str) -> List[str]:
	# Simple sentence splitter using punctuation. Keeps abbreviations imperfectly, but fine for chunking.
	sentences = re.split(r'(?<=[.!?])\s+', text.strip())
	return [s.strip() for s in sentences if s.strip()]


def chunk_fixed(text: str, size: int = FIXED_CHUNK_WORDS, overlap: int = FIXED_OVERLAP) -> List[str]:
	words = text.split()
	if len(words) <= size:
		return [text]
	chunks = []
	step = size - overlap
	for start in range(0, len(words), step):
		end = start + size
		chunk = ' '.join(words[start:end])
		chunks.append(chunk)
		if end >= len(words):
			break
	return chunks


def chunk_semantic(text: str, max_words: int = SEMANTIC_MAX_WORDS) -> List[str]:
	sentences = split_sentences(text)
	if not sentences:
		return []
	chunks = []
	current = []
	current_count = 0
	for s in sentences:
		s_words = s.split()
		if len(s_words) > max_words:
			# fallback to fixed chunking for a very long sentence
			if current:
				chunks.append(' '.join(current))
				current = []
				current_count = 0
			chunks.extend(chunk_fixed(s, size=max_words, overlap=int(max_words * 0.1)))
			continue
		if current_count + len(s_words) <= max_words:
			current.append(s)
			current_count += len(s_words)
		else:
			chunks.append(' '.join(current))
			current = [s]
			current_count = len(s_words)
	if current:
		chunks.append(' '.join(current))
	return chunks


def ensure_index(pc: Pinecone, name: str, dimension: int) -> None:
	existing = pc.list_indexes()
	existing_names = []
	for e in existing:
		try:
			existing_names.append(e.name)
		except Exception:
			existing_names.append(e)
	if name not in existing_names:
		print(f"Creating index {name} (dim={dimension})...")
		pc.create_index(name=name, dimension=dimension, metric="cosine", spec=ServerlessSpec(cloud="aws", region="us-east-1"))


def upload_chunks(pc: Pinecone, index_name: str, vectors: List[tuple], batch_size: int = BATCH_SIZE) -> None:
	index = pc.Index(index_name)
	buffer = []
	for v in tqdm(vectors, desc=f"Uploading to {index_name}"):
		buffer.append(v)
		if len(buffer) >= batch_size:
			index.upsert(vectors=buffer)
			buffer = []
	if buffer:
		index.upsert(vectors=buffer)


def main() -> None:
	if "PINECONE_API_KEY" not in os.environ:
		raise RuntimeError("PINECONE_API_KEY not set in environment")

	pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
	model = SentenceTransformer(MODEL_NAME)

	df = pd.read_parquet(INPUT_PARQUET).reset_index(drop=True)
	# select top N by abstract length
	df["_abs_len"] = df["abstract"].fillna("").astype(str).map(lambda x: len(x.split()))
	top_df = df.sort_values("_abs_len", ascending=False).head(TOP_N).reset_index(drop=True)

	ensure_index(pc, PC_INDEX_FIXED, VECTOR_DIM)
	ensure_index(pc, PC_INDEX_SEMANTIC, VECTOR_DIM)

	fixed_vectors = []
	semantic_vectors = []

	for paper_idx, row in tqdm(top_df.iterrows(), total=len(top_df), desc="Preparing chunks"):
		text = str(row["abstract"]).strip()
		title = str(row.get("title", ""))
		arxiv_id = str(row.get("id", ""))
		year = int(row.get("year", 0)) if not pd.isna(row.get("year", None)) else None
		category = str(row.get("category", ""))

		fixed_chunks = chunk_fixed(text)
		semantic_chunks = chunk_semantic(text)

		# prepare fixed
		for ci, chunk in enumerate(fixed_chunks):
			uid = f"paper_{paper_idx}_fixed_{ci}"
			meta = {
				"arxiv_id": arxiv_id,
				"title": title,
				"chunk_text": chunk[:500],
				"chunk_index": ci,
				"year": year,
				"category": category,
			}
			fixed_vectors.append((uid, chunk, meta))

		# prepare semantic
		for ci, chunk in enumerate(semantic_chunks):
			uid = f"paper_{paper_idx}_semantic_{ci}"
			meta = {
				"arxiv_id": arxiv_id,
				"title": title,
				"chunk_text": chunk[:500],
				"chunk_index": ci,
				"year": year,
				"category": category,
			}
			semantic_vectors.append((uid, chunk, meta))

	# encode and upload in batches to avoid storing all embeddings
	def encode_and_upload(vs, index_name):
		texts = [t for (_id, t, _m) in vs]
		ids = [_id for (_id, _t, _m) in vs]
		metas = [_m for (_id, _t, _m) in vs]
		embeddings = model.encode(texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True)
		to_upsert = []
		for i, eid in enumerate(ids):
			to_upsert.append((eid, embeddings[i].tolist(), metas[i]))
			# flush in chunks to Pinecone
			if len(to_upsert) >= BATCH_SIZE:
				upload_chunks(pc, index_name, to_upsert, batch_size=BATCH_SIZE)
				to_upsert = []
		if to_upsert:
			upload_chunks(pc, index_name, to_upsert, batch_size=BATCH_SIZE)

	print("\nEncoding and uploading fixed-size chunks...")
	encode_and_upload(fixed_vectors, PC_INDEX_FIXED)
	print("\nEncoding and uploading semantic chunks...")
	encode_and_upload(semantic_vectors, PC_INDEX_SEMANTIC)

	# final stats
	idx_fixed = pc.Index(PC_INDEX_FIXED)
	idx_sem = pc.Index(PC_INDEX_SEMANTIC)
	stats_fixed = idx_fixed.describe_index_stats()
	stats_sem = idx_sem.describe_index_stats()
	print(f"\nFixed index stats: {stats_fixed}")
	print(f"Semantic index stats: {stats_sem}")


if __name__ == "__main__":
	main()

