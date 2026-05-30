import os
import json
from dotenv import load_dotenv

load_dotenv()
from pinecone import Pinecone

api = os.environ.get("PINECONE_API_KEY")
if not api:
    print("PINECONE_API_KEY not found in environment or .env")
    raise SystemExit(1)

pc = Pinecone(api_key=api)
resp = pc.list_indexes()
indexes = resp.get("indexes") if isinstance(resp, dict) and "indexes" in resp else resp

for im in indexes:
    if isinstance(im, dict):
        name = im.get("name")
        dim = im.get("dimension")
    else:
        # IndexModel or string
        try:
            name = im.name
        except Exception:
            name = str(im)
        try:
            dim = getattr(im, "dimension", None)
        except Exception:
            dim = None

    print("\n--- {} (dimension={}) ---".format(name, dim))
    try:
        idx = pc.Index(name)
        stats = idx.describe_index_stats()
        # pretty print
        try:
            print(json.dumps(stats, indent=2, default=str))
        except Exception:
            print(stats)
        # try extract common counts if present
        if isinstance(stats, dict):
            tv = stats.get("totalVectorCount") or stats.get("total_vector_count")
            if tv is not None:
                print("total_vector_count:", tv)
    except Exception as e:
        print("error describing index:", e)
