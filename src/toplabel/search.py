"""What to read next. Pure bookkeeping: no model code in here."""

from __future__ import annotations

import heapq

import numpy as np

from .trie import LabelTrie


class Scoring:
    """Turns a label's log probability into its score, and bounds unfinished labels.

    sum:  log P(label) + offset
    mean: log P(label) / tokens + offset

    A longer path can only lose log probability, so for any label below a node
    `bound` is never lower than the label's final score.
    """

    def __init__(self, trie: LabelTrie, mode: str = "sum", offset: np.ndarray | None = None):
        if mode not in ("sum", "mean"):
            raise ValueError(f"mode must be 'sum' or 'mean', not {mode!r}")
        self.trie, self.mode = trie, mode
        self.offset = np.zeros(trie.n_labels) if offset is None else np.asarray(offset, float)
        if self.offset.shape != (trie.n_labels,) or not np.isfinite(self.offset).all():
            raise ValueError("offset must be one finite number per label")
        self._best_offset = trie.subtree_max(self.offset)
        self._longest = trie.subtree_max(trie.length.astype(float))

    def final(self, labels: np.ndarray, logp: np.ndarray) -> np.ndarray:
        if self.mode == "mean":
            logp = logp / self.trie.length[labels]
        return logp + self.offset[labels]

    def bound(self, nodes: np.ndarray, logp: np.ndarray) -> np.ndarray:
        if self.mode == "mean":
            logp = logp / self._longest[nodes]
        return logp + self._best_offset[nodes]


class BestFirst:
    """Search state of one text. Stops once nothing unread can beat the best k labels."""

    def __init__(self, scoring: Scoring, top_k: int = 1, width: int = 8, prob_tol: float = 1.0):
        self.s, self.t = scoring, scoring.trie
        self.k, self.width, self.prob_tol = min(top_k, self.t.n_labels), width, prob_tol
        self.heap: list[tuple[float, int, int]] = []  # (-bound, group, position in group)
        self.groups: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        self.labels = np.empty(0, dtype=int)
        self.logp = np.empty(0)
        self.score = np.empty(0)
        self.done = False

    def expand(self, node: int, child_logp: np.ndarray) -> None:
        """Children of `node` are now known; `child_logp` is for the whole path to each."""
        kids = np.arange(self.t.start[node], self.t.end[node])
        leaf = self.t.leaf[kids]
        ends = leaf >= 0
        if ends.any():
            self.labels = np.append(self.labels, leaf[ends])
            self.logp = np.append(self.logp, child_logp[ends])
            self.score = np.append(self.score, self.s.final(leaf[ends], child_logp[ends]))
        if not ends.all():
            kids, logp = kids[~ends], child_logp[~ends]
            bound = self.s.bound(kids, logp)
            order = np.argsort(-bound, kind="stable")
            self.groups.append((kids[order], logp[order], bound[order]))
            heapq.heappush(self.heap, (-bound[order[0]], len(self.groups) - 1, 0))

    def _kth(self) -> float:
        if len(self.score) < self.k:
            return -np.inf
        return float(np.partition(self.score, -self.k)[-self.k])

    def next_reads(self) -> list[tuple[list[int], float]]:
        """Runs of nodes to read now, each with the log probability of its first node."""
        kth = self._kth()
        certified = not self.heap or -self.heap[0][0] <= kth
        if certified and self._prob_width() <= self.prob_tol:
            self.done = True
            return []
        out = []
        while self.heap and len(out) < self.width and (certified or -self.heap[0][0] > kth):
            _, g, i = heapq.heappop(self.heap)
            kids, logp, bound = self.groups[g]
            if i + 1 < len(kids):
                heapq.heappush(self.heap, (-bound[i + 1], g, i + 1))
            out.append((self.t.forced_run(int(kids[i])), float(logp[i])))
        return out

    def _open(self, use_offset: bool) -> np.ndarray:
        """Log upper bound on the probability mass below each unread node."""
        parts = [np.empty(0)]
        for _, g, i in self.heap:
            kids, logp, _ = self.groups[g]
            parts.append(logp[i:] + (self.s._best_offset[kids[i:]] if use_offset else 0.0))
        return np.concatenate(parts)

    def _prob_width(self) -> float:
        if self.prob_tol >= 1 or self.s.mode == "mean":
            return 0.0
        low, high = self.probability()
        return high - low

    def probability(self) -> tuple[float, float]:
        """Bounds on P(best label | the answer is one of the labels), offsets included."""
        top = self.score.max()
        known = np.exp(self.score - top).sum()
        rest = np.exp(self._open(True) - top).sum()
        return float(1 / (known + rest)), float(1 / known)

    def coverage(self) -> tuple[float, float]:
        """Bounds on the probability that the model would answer with any of the labels."""
        known = np.exp(self.logp).sum()
        return float(known), float(min(1.0, known + np.exp(self._open(False)).sum()))

    def margin(self) -> float:
        """How far the winner is ahead of everything else, read or unread."""
        rest = [-self.heap[0][0]] if self.heap else []
        if len(self.score) > 1:
            rest.append(float(np.partition(self.score, -2)[-2]))
        return float(self.score.max() - max(rest)) if rest else float("inf")

    def top(self) -> list[tuple[int, float]]:
        order = np.lexsort((self.labels, -self.score))[: self.k]
        return [(int(self.labels[i]), float(self.score[i])) for i in order]


class Greedy:
    """The usual shortcut: take the best allowed token at every step and never go back."""

    def __init__(self, trie: LabelTrie):
        self.t, self.done, self.label, self._next = trie, False, -1, None

    def expand(self, node: int, child_logp: np.ndarray) -> None:
        i = int(np.argmax(child_logp))
        child = int(self.t.start[node]) + i
        if self.t.leaf[child] >= 0:
            self.label, self.done = int(self.t.leaf[child]), True
        else:
            self._next = (self.t.forced_run(child), float(child_logp[i]))

    def next_reads(self) -> list[tuple[list[int], float]]:
        return [] if self.done else [self._next]


class Exhaustive:
    """Read the whole tree, level by level."""

    def __init__(self, trie: LabelTrie, width: int = 256):
        self.t, self.width, self.pos, self.done = trie, width, 0, False
        self.node_logp = np.full(len(trie), np.nan)

    def expand(self, node: int, child_logp: np.ndarray) -> None:
        self.node_logp[self.t.start[node] : self.t.end[node]] = child_logp

    def next_reads(self) -> list[tuple[list[int], float]]:
        nodes = self.t.internal[self.pos : self.pos + self.width]
        if not len(nodes):
            self.done = True
            return []
        # nodes whose own score is not known yet have to wait for the next round
        ready = nodes[~np.isnan(self.node_logp[nodes])]
        self.pos += len(ready)
        return [([int(n)], float(self.node_logp[n])) for n in ready]

    def label_logp(self) -> np.ndarray:
        return self.node_logp[self.t.leaf_node]
