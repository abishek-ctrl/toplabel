"""What to read next. Pure bookkeeping: no model code in here."""

from __future__ import annotations

import numpy as np

from .trie import LabelTrie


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
