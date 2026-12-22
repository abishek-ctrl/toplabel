"""Token tree over a fixed set of labels."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


class LabelTrie:
    """Every root-to-leaf path is one label's tokens followed by the terminator.

    Nodes are numbered level by level, so the children of a node are a contiguous
    range and every child has a larger number than its parent. Node 0 is the prompt.
    """

    def __init__(self, token_lists: Sequence[Sequence[int]], terminator: int):
        if not token_lists:
            raise ValueError("need at least one label")
        seqs = [(*map(int, toks), int(terminator)) for toks in token_lists]
        seen: dict[tuple[int, ...], int] = {}
        for y, s in enumerate(seqs):
            if len(s) == 1:
                raise ValueError(f"label {y} has no tokens")
            if terminator in s[:-1]:
                raise ValueError(f"label {y} contains the terminator token")
            if s in seen:
                raise ValueError(f"labels {seen[s]} and {y} have the same tokens")
            seen[s] = y

        order = sorted(range(len(seqs)), key=seqs.__getitem__)
        token, parent, depth, leaf = [-1], [-1], [0], [-1]
        start, end = [0], [0]
        groups = [(0, order)]  # (node, labels below it), in node order
        for node, members in groups:
            d = depth[node]
            start[node] = len(token)
            i = 0
            while i < len(members):
                t = seqs[members[i]][d]
                j = i
                while j < len(members) and seqs[members[j]][d] == t:
                    j += 1
                child = len(token)
                is_leaf = d + 1 == len(seqs[members[i]])
                token.append(t)
                parent.append(node)
                depth.append(d + 1)
                leaf.append(members[i] if is_leaf else -1)
                start.append(0)
                end.append(0)
                if not is_leaf:
                    groups.append((child, members[i:j]))
                i = j
            end[node] = len(token)

        self.token = np.array(token)
        self.parent = np.array(parent)
        self.depth = np.array(depth)
        self.leaf = np.array(leaf)  # label index at leaves, -1 elsewhere
        self.start = np.array(start)
        self.end = np.array(end)
        self.n_labels = len(seqs)
        self.leaf_node = np.empty(self.n_labels, dtype=int)
        is_leaf = self.leaf >= 0
        self.leaf_node[self.leaf[is_leaf]] = np.flatnonzero(is_leaf)
        self.length = self.depth[self.leaf_node]  # tokens per label, terminator included
        self.internal = np.flatnonzero(~is_leaf)[1:]  # nodes the model may have to read

    def __len__(self) -> int:
        return len(self.token)

    def subtree_max(self, value_per_label: np.ndarray) -> np.ndarray:
        """Largest value among the labels below each node."""
        out = np.full(len(self), -np.inf)
        out[self.leaf_node] = value_per_label
        for d in range(int(self.depth.max()), 0, -1):  # deepest level first
            nodes = np.flatnonzero(self.depth == d)
            np.maximum.at(out, self.parent[nodes], out[nodes])
        return out

    def forced_run(self, node: int) -> list[int]:
        """`node` and the nodes that must follow it because there is no other choice."""
        run = [node]
        while self.end[node] - self.start[node] == 1 and self.leaf[self.start[node]] < 0:
            node = int(self.start[node])
            run.append(node)
        return run
