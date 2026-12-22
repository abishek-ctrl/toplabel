"""The guarantee: same answer as scoring every label, on many random label sets."""

import random

import numpy as np
import torch
from conftest import END, random_labels, random_prompts

from toplabel.engine import Engine
from toplabel.search import Exhaustive
from toplabel.trie import LabelTrie


def plain_scores(model, prompt, labels):
    """Reference: one ordinary forward pass per label, no cache, no custom mask."""
    out = []
    for lab in labels:
        ids = torch.tensor([prompt + lab + [END]])
        logp = model(input_ids=ids).logits[0].log_softmax(-1)
        at = torch.arange(len(prompt) - 1, ids.shape[1] - 1)
        out.append(float(logp[at, ids[0, len(prompt) :]].sum()))
    return np.array(out)


@torch.no_grad()
def test_tree_pass_matches_plain_scoring(model):
    rng = random.Random(1)
    labels, prompts = random_labels(rng, 25), random_prompts(rng, 5)
    trie = LabelTrie(labels, END)
    rows = Engine(model, trie, batch_size=3).run(prompts, lambda: Exhaustive(trie, width=7))
    for p, row in zip(prompts, rows, strict=True):
        want = plain_scores(model, p, labels)
        np.testing.assert_allclose(row.search.label_logp(), want, atol=1e-5)
