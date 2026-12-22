"""The guarantee: same answer as scoring every label, on many random label sets."""

import random

import numpy as np
import pytest
import torch
from conftest import END, build, random_labels, random_prompts

from toplabel.engine import Engine
from toplabel.search import BestFirst, Exhaustive, Greedy, Scoring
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


@pytest.mark.parametrize("mode", ["sum", "mean"])
@pytest.mark.parametrize("with_offset", [False, True])
def test_best_first_is_exact(llama, mode, with_offset):
    saved = 0
    for seed in range(25):
        rng = random.Random(seed)
        labels = random_labels(rng, rng.randint(1, 60))
        prompts = random_prompts(rng, 4)
        trie = LabelTrie(labels, END)
        offset = np.array([rng.gauss(0, 2) for _ in labels]) if with_offset else None
        scoring, engine = Scoring(trie, mode, offset), Engine(llama, trie, batch_size=3)
        k, width = rng.choice([1, 3]), rng.choice([1, 2, 8])
        full = engine.run(prompts, lambda t=trie: Exhaustive(t))
        fast = engine.run(prompts, lambda s=scoring, k=k, w=width: BestFirst(s, k, w))
        for a, b in zip(full, fast, strict=True):
            score = scoring.final(np.arange(len(labels)), a.search.label_logp())
            want = np.argsort(-score)[: min(k, len(labels))]
            assert [y for y, _ in b.search.top()] == want.tolist()
            np.testing.assert_allclose([v for _, v in b.search.top()], score[want], atol=1e-5)
            others = np.delete(score, want[0])
            true_margin = score[want[0]] - others.max() if len(others) else np.inf
            assert b.search.margin() <= true_margin + 1e-5
            assert b.search.margin() >= -1e-5
            assert b.nodes_read <= a.nodes_read
            saved += a.nodes_read - b.nodes_read
    assert saved > 0


@pytest.mark.parametrize("tol", [1.0, 0.05, 0.0])
def test_probability_bounds_hold_the_truth(llama, tol):
    for seed in range(15):
        rng = random.Random(100 + seed)
        labels, prompts = random_labels(rng, 40), random_prompts(rng, 3)
        trie = LabelTrie(labels, END)
        offset = np.array([rng.gauss(0, 1) for _ in labels])
        scoring, engine = Scoring(trie, "sum", offset), Engine(llama, trie)
        full = engine.run(prompts, lambda t=trie: Exhaustive(t))
        fast = engine.run(prompts, lambda s=scoring: BestFirst(s, 1, 2, tol))
        for a, b in zip(full, fast, strict=True):
            logp = a.search.label_logp()
            score = logp + offset
            p = np.exp(score.max()) / np.exp(score).sum()
            low, high = b.search.probability()
            assert low - 1e-6 <= p <= high + 1e-6
            assert high - low <= tol + 1e-6
            low, high = b.search.coverage()
            assert low - 1e-6 <= np.exp(logp).sum() <= high + 1e-6


def test_batching_does_not_change_answers(llama):
    rng = random.Random(7)
    labels, prompts = random_labels(rng, 50), random_prompts(rng, 9)
    trie = LabelTrie(labels, END)
    scoring = Scoring(trie)
    one = Engine(llama, trie, batch_size=1).run(prompts, lambda: BestFirst(scoring))
    many = Engine(llama, trie, batch_size=9).run(prompts, lambda: BestFirst(scoring))
    shared = [[3, 4, 5, 6] + p for p in prompts]
    alone = [Engine(llama, trie).run([p], lambda: BestFirst(scoring))[0] for p in shared]
    together = Engine(llama, trie, batch_size=4).run(shared, lambda: BestFirst(scoring))
    for x, y in [*zip(one, many, strict=True), *zip(alone, together, strict=True)]:
        assert x.search.top()[0][0] == y.search.top()[0][0]
        assert x.search.top()[0][1] == pytest.approx(y.search.top()[0][1], abs=1e-5)
        assert x.nodes_read == y.nodes_read


@torch.no_grad()
def test_greedy_matches_step_by_step_argmax_and_can_be_wrong():
    model, wrong = build("llama", seed=3), 0
    for seed in range(12):
        rng = random.Random(seed)
        labels, prompts = random_labels(rng, 30), random_prompts(rng, 4)
        trie = LabelTrie(labels, END)
        engine = Engine(model, trie)
        got = [r.search.label for r in engine.run(prompts, lambda t=trie: Greedy(t))]
        for p, g in zip(prompts, got, strict=True):
            left, step = [lab + [END] for lab in labels], 0
            seq: list[int] = []
            while True:
                logits = model(input_ids=torch.tensor([p + seq])).logits[0, -1]
                options = sorted({s[step] for s in left})
                t = max(options, key=lambda t: float(logits[t]))
                seq, left = seq + [t], [s for s in left if s[step] == t]
                step += 1
                if t == END:
                    break
            assert labels[g] + [END] == seq
            wrong += g != int(plain_scores(model, p, labels).argmax())
    assert wrong > 0


def test_offset_must_match_labels():
    trie = LabelTrie([[2], [3]], END)
    with pytest.raises(ValueError, match="one finite number"):
        Scoring(trie, "sum", np.zeros(3))
    with pytest.raises(ValueError, match="mode"):
        Scoring(trie, "median")
