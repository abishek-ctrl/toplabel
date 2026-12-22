"""Context for the accuracy numbers: a small embedding model picking the nearest label name.

usage: embed.py [MODEL]
"""

import json
import sys
from pathlib import Path

import numpy as np
import tasks
import torch
from transformers import AutoModel, AutoTokenizer

NAME = sys.argv[1] if len(sys.argv) > 1 else "BAAI/bge-small-en-v1.5"
SETS = {
    "banking77": (100, 400),
    "clinc150": (100, 400),
    "dbpedia219": (100, 300),
    "esco3007": (0, 300),
}
tok = AutoTokenizer.from_pretrained(NAME)
model = AutoModel.from_pretrained(NAME).eval()


@torch.inference_mode()
def embed(texts):
    out = []
    for i in range(0, len(texts), 64):
        x = tok(
            texts[i : i + 64], padding=True, truncation=True, max_length=256, return_tensors="pt"
        )
        out.append(torch.nn.functional.normalize(model(**x).last_hidden_state[:, 0], dim=-1))
    return torch.cat(out).numpy()


out = {}
for task, (n_tune, n_test) in SETS.items():
    labels, rows, _ = tasks.load(task, n_tune + n_test, False)
    texts, gold = [t for t, _ in rows][n_tune:], np.array([int(g) for _, g in rows][n_tune:])
    best = (embed(texts) @ embed(labels).T).argmax(1)
    out[task] = {"accuracy": 100 * float((best == gold).mean()), "texts": len(gold)}
    print(task, out[task], flush=True)
Path(__file__).parent.joinpath("results", "embed.json").write_text(
    json.dumps({"model": NAME, **out})
)
