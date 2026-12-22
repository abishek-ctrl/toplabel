"""Greedy, beam and exact answers on the same texts. Saves per-text results as JSON.

usage: accuracy.py MODEL TASK N_TUNE N_TEST [listed]     (DTYPE=float16 for models that do not fit)
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import tasks
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from toplabel import LabelRanker


def beam(trie, node_logp, k):
    """Beam search over the valid labels, replayed on the full set of scores."""
    live, best = [0], (-np.inf, -1)
    while live:
        kids = np.concatenate([np.arange(trie.start[n], trie.end[n]) for n in live])
        kids = kids[np.argsort(-node_logp[kids], kind="stable")][:k]
        for c in kids[trie.leaf[kids] >= 0]:
            best = max(best, (node_logp[c], int(trie.leaf[c])))
        live = kids[trie.leaf[kids] < 0].tolist()
    return best[1]


def main():
    name, task, n_tune, n_test = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    listed = sys.argv[5:] == ["listed"]
    labels, rows, template = tasks.load(task, n_tune + n_test, listed)
    texts, y = [t for t, _ in rows], [int(g) for _, g in rows]
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = getattr(torch, os.environ.get("DTYPE", "float32"))
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(device)
    r = LabelRanker(model, tok, labels, template, chat=True, batch_size=8)
    out = dict(
        model=name, task=task, dtype=str(dtype), listed=listed, labels=len(labels), n_tune=n_tune
    )
    out |= dict(tree_nodes=len(r.trie.internal), check=r.check(texts[0]))
    tune, test = texts[:n_tune], texts[n_tune:]
    out["gold"] = y[n_tune:]
    t0 = time.time()
    exact = r.predict(test)
    out["exact"], out["exact_nodes"] = [p.index for p in exact], [p.nodes_read for p in exact]
    out["ties"] = [p.tie for p in exact]
    out["bounds"] = [(*p.probability, *p.coverage) for p in exact]
    out["greedy"] = r.greedy(test)
    print(task, f"exact+greedy {time.time() - t0:.0f}s", flush=True)
    # brute force: every label of every text (or of the first few when the tree is large)
    n_full = len(test) if len(labels) < 1000 else 24
    full = r.read_everything(test[:n_full])
    logp = np.array([f.search.label_logp() for f in full])
    out["brute"] = logp.argmax(1).tolist()
    p = np.exp(logp - np.logaddexp.reduce(logp, axis=1, keepdims=True))
    out["brute_probability"] = p.max(1).tolist()
    out["brute_coverage"] = np.exp(logp).sum(1).tolist()
    for k in (4, 8, 16):
        out[f"beam{k}"] = [beam(r.trie, f.search.node_logp, k) for f in full]
    print(task, f"brute force {time.time() - t0:.0f}s", flush=True)
    if n_tune:
        out["tune_accuracy"] = r.fit_prior(tune, y[:n_tune])
        out["prior_strength"] = r.prior_strength
        prior = r.predict(test)
        out["prior"], out["prior_nodes"] = [p.index for p in prior], [p.nodes_read for p in prior]
        out["prior_brute"] = (logp + r.offset).argmax(1).tolist()
        print(task, f"prior {time.time() - t0:.0f}s", flush=True)
    f = Path(__file__).parent / "results" / f"{name.split('/')[-1]}_{task}{'_listed' * listed}.json"
    f.write_text(json.dumps(out))
    print("saved", f.name, flush=True)


if __name__ == "__main__":
    main()
