"""Download a public, frozen multilingual encoder; never sends training text."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("HF_HOME", str(ROOT / ".hf_cache"))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from huggingface_hub import HfApi, hf_hub_download

REPO = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
api = HfApi(token=False)
target = ROOT / "assets/encoder"
existing = target / "provenance.json"
revision = json.loads(existing.read_text())["revision"] if existing.exists() else None
info = api.model_info(REPO, revision=revision)
available = {item.rfilename for item in info.siblings}
files = ["onnx/model_qint8_arm64.onnx", "tokenizer.json", "tokenizer_config.json", "config.json",
         "special_tokens_map.json", "sentence_bert_config.json", "1_Pooling/config.json", "README.md"]
hashes = {}
for name in files:
    if name not in available:
        continue
    path = Path(hf_hub_download(REPO, name, revision=info.sha, local_dir=target, token=False))
    hashes[name] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size}
    print(name, path.stat().st_size, flush=True)
assert "tokenizer.json" in hashes and "onnx/model_qint8_arm64.onnx" in hashes
(target / "provenance.json").write_text(json.dumps({"repo": REPO, "revision": info.sha,
    "quantization": "official qint8 arm64 ONNX export; CPU runtime", "files": hashes}, indent=2), encoding="utf-8")
