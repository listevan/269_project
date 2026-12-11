"""Which model did the released OPSA checkpoint start from? Relative L2 distance of its weights to two candidates.

    python tools/checkpoint_weight_distance.py     # needs torch, safetensors and huggingface_hub; downloads about 10 GB

Result on 2026-12-11: 0.00034 to Qwen/Qwen3-1.7B and 0.05432 to Qwen/Qwen3-1.7B-Base, so the checkpoint started
from Qwen/Qwen3-1.7B, the model the studies call the base model."""
import json, sys
from pathlib import Path
import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open

def index(repo):
    d = Path(snapshot_download(repo, allow_patterns=["*.safetensors", "*.json", "README.md"]))
    where = {}
    for f in sorted(d.glob("*.safetensors")):
        with safe_open(str(f), framework="pt") as h:
            for k in h.keys():
                where[k] = f
    return d, where

def get(where, k):
    with safe_open(str(where[k]), framework="pt") as h:
        return h.get_tensor(k).double()

ck_dir, ck = index("Tuwhy/Qwen3-1.7B-OPSA")
print("checkpoint files:", sorted(p.name for p in ck_dir.iterdir()), flush=True)
card = ck_dir / "README.md"
if card.exists():
    print("--- model card (first 40 lines) ---"); print("\n".join(card.read_text().splitlines()[:40])); print("---", flush=True)
for repo in ("Qwen/Qwen3-1.7B", "Qwen/Qwen3-1.7B-Base"):
    _, ref = index(repo)
    shared = sorted(set(ck) & set(ref))
    d2 = n2 = 0.0; same = 0; biggest = []
    for k in shared:
        a, b = get(ck, k), get(ref, k)
        if a.shape != b.shape:
            print("shape differs:", k, tuple(a.shape), tuple(b.shape)); continue
        diff = float(((a - b) ** 2).sum()); d2 += diff; n2 += float((b ** 2).sum()); same += diff == 0.0
        biggest.append((diff / max(float((b ** 2).sum()), 1e-30), k))
    print(f"{repo}: {len(shared)} shared tensors of {len(ck)} in the checkpoint and {len(ref)} in the candidate; "
          f"identical tensors {same}; relative L2 distance {(d2 / n2) ** 0.5:.5f}", flush=True)
