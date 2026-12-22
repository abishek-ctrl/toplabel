"""Public API."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch

from .engine import Engine
from .search import BestFirst, Exhaustive, Greedy, Scoring
from .trie import LabelTrie


@dataclass(frozen=True)
class Prediction:
    label: str
    index: int
    score: float
    probability: tuple[float, float] | None  # bounds, among the given labels ("sum" mode only)
    coverage: tuple[float, float]  # bounds on P(the model answers with any of the labels)
    margin: float  # score lead over every other label, read or unread
    top: list[tuple[str, float]]
    tie: bool  # the lead is within the rounding error of the model's number format
    nodes_read: int
    rounds: int


class LabelRanker:
    """Exact best label under a causal LM, for a fixed set of labels.

    template: text with a `{text}` slot. With chat=True it becomes a user message.
    label_prefix: put in front of every label before tokenising, e.g. " " after "Label:".
    """

    def __init__(
        self,
        model,
        tokenizer,
        labels: Sequence[str],
        template: str = "{text}",
        *,
        chat: bool = False,
        label_prefix: str = "",
        scoring: str = "sum",
        batch_size: int = 16,
        width: int = 8,
    ):
        if "{text}" not in template:
            raise ValueError("template needs a {text} slot")
        self.model, self.tokenizer = model.eval(), tokenizer
        self.labels = list(labels)
        self.template, self.chat, self.width, self.scoring = template, chat, width, scoring
        tokens = [
            tokenizer(label_prefix + s, add_special_tokens=False)["input_ids"] for s in self.labels
        ]
        end = tokenizer.eos_token_id
        if end is None:
            raise ValueError("the tokenizer has no end token to close a label with")
        self.trie = LabelTrie(tokens, end)
        self.engine = Engine(model, self.trie, batch_size)
        self.offset = np.zeros(len(self.labels))
        self.prior_strength = 0.0
        # how far two correct ways of computing the same score can differ
        self.noise = 1e-3 if self.engine.dtype in (torch.float32, torch.float64) else 0.1

    # prompts -----------------------------------------------------------------------------

    def encode(self, text: str) -> list[int]:
        prompt = self.template.replace("{text}", text)
        if self.chat:
            prompt = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
            )
        return list(self.tokenizer(prompt, add_special_tokens=not self.chat)["input_ids"])

    # answers -----------------------------------------------------------------------------

    def predict(
        self, texts: Sequence[str], top_k: int = 1, prob_tol: float = 1.0
    ) -> list[Prediction]:
        """Exact top-k labels. Set prob_tol=0.01 to pin the probability down to one point."""
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        scoring = Scoring(self.trie, self.scoring, self.offset)
        rows = self.engine.run(
            [self.encode(t) for t in texts],
            lambda: BestFirst(scoring, top_k, self.width, prob_tol),
        )
        out = []
        for row in rows:
            s, top = row.search, row.search.top()
            out.append(
                Prediction(
                    label=self.labels[top[0][0]],
                    index=top[0][0],
                    score=top[0][1],
                    probability=s.probability() if self.scoring == "sum" else None,
                    coverage=s.coverage(),
                    margin=s.margin(),
                    tie=s.margin() < self.noise,
                    top=[(self.labels[y], v) for y, v in top],
                    nodes_read=row.nodes_read,
                    rounds=row.rounds,
                )
            )
        return out

    def greedy(self, texts: Sequence[str]) -> list[int]:
        """What ordinary constrained decoding returns. For comparison only."""
        rows = self.engine.run([self.encode(t) for t in texts], lambda: Greedy(self.trie))
        return [row.search.label for row in rows]

    def read_everything(self, texts: Sequence[str]) -> list:
        """Whole-tree searches, in batches small enough for the cache of a big tree."""
        batch = min(self.engine.batch_size, max(1, 8192 // len(self.trie.internal)))
        engine = Engine(self.engine.model, self.trie, batch)
        width = max(8, 512 // batch)
        return engine.run([self.encode(t) for t in texts], lambda: Exhaustive(self.trie, width))

    def score_all(self, texts: Sequence[str]) -> np.ndarray:
        """Log probability of every label for every text, by reading the whole tree."""
        rows = self.read_everything(texts)
        return np.array([row.search.label_logp() for row in rows]).reshape(-1, len(self.labels))

    # prior correction ----------------------------------------------------------------------

    def label_prior(self, blank_texts: Sequence[str] = ("N/A", "", "...")) -> np.ndarray:
        """How much the model likes each label before seeing a real text."""
        logp = self.score_all(blank_texts)
        prior = np.logaddexp.reduce(logp, axis=0) - np.log(len(logp))
        return prior / self.trie.length if self.scoring == "mean" else prior

    def set_prior(self, prior: np.ndarray, strength: float) -> None:
        self.offset, self.prior_strength = -strength * np.asarray(prior, float), float(strength)

    def fit_prior(
        self,
        texts: Sequence[str],
        labels: Sequence[int],
        strengths: Sequence[float] = tuple(np.linspace(0, 1, 11)),
    ) -> dict[float, float]:
        """Pick how strongly to subtract the prior, by accuracy on a few labelled texts."""
        if len(texts) != len(labels) or not len(texts):
            raise ValueError("need the same number of texts and labels, at least one")
        prior, logp, y = self.label_prior(), self.score_all(texts), np.asarray(labels)
        base = logp / self.trie.length if self.scoring == "mean" else logp
        accuracy = {float(s): float(np.mean((base - s * prior).argmax(1) == y)) for s in strengths}
        self.set_prior(prior, max(accuracy, key=accuracy.get))
        return accuracy

    # self-check ----------------------------------------------------------------------------

    @torch.inference_mode()
    def check(self, text: str = "hello", labels: int = 4, tolerance: float | None = None) -> float:
        """Compare the tree pass with plain scoring, one label at a time.

        Raises if this model does not honour custom attention masks or positions. Those errors
        are whole nats, so the default tolerance leaves room for rounding: 0.02 in full
        precision, 0.5 in half.
        """
        if tolerance is None:
            tolerance = 0.02 if self.noise < 0.01 else 0.5
        prompt, tree = self.encode(text), self.score_all([text])[0]
        worst = 0.0
        for y in np.linspace(0, len(self.labels) - 1, min(labels, len(self.labels))).astype(int):
            node, path = int(self.trie.leaf_node[y]), []
            while node:
                path.append(int(self.trie.token[node]))
                node = int(self.trie.parent[node])
            ids = torch.tensor([prompt + path[::-1]], device=self.model.device)
            logp = self.model(input_ids=ids).logits[0].float().log_softmax(-1)
            at = torch.arange(len(prompt) - 1, ids.shape[1] - 1, device=ids.device)
            worst = max(worst, abs(float(logp[at, ids[0, len(prompt) :]].sum()) - tree[y]))
        if worst > tolerance:
            raise RuntimeError(f"tree scoring is off by {worst:.3f} nats on this model")
        return worst
