"""Encode supplied texts with a frozen external model; no labels enter the encoder."""
import hashlib
import json
import time
import numpy as np
from r2_models import SemanticEncoder
from run import ROOT, DATA, data, dump

_, texts, _ = data()
start = time.perf_counter()
encoder = SemanticEncoder(ROOT / "assets/encoder")
chunks = []
for i in range(0, len(texts), 128):
    chunks.append(encoder.encode(texts[i:i+128]))
    print(f"Encoded {min(i+128, len(texts))}/{len(texts)}", flush=True)
vectors = np.concatenate(chunks)
np.save(ROOT / "assets/embeddings.npy", vectors)
dump(ROOT / "assets/embeddings.json", {"data_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
    "encoder_provenance": json.loads((ROOT / "assets/encoder/provenance.json").read_text()),
    "shape": list(vectors.shape), "seconds": time.perf_counter()-start,
    "max_tokens": 128, "pooling": "masked mean, followed by L2", "labels_used": False})
