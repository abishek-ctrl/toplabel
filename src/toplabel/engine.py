"""Runs searches on a Hugging Face causal LM.

Each text keeps one growing KV cache. Tree nodes are appended to it as ordinary tokens,
and the attention mask lets a node see only the prompt and its own ancestors. No cache
is ever copied per branch, and many nodes from many texts go through in one pass.
"""

from __future__ import annotations

import copy
import inspect
from collections.abc import Sequence

import numpy as np
import torch
from transformers.cache_utils import DynamicCache

from .trie import LabelTrie


class _Row:
    def __init__(self, search, prompt_len: int, visible: np.ndarray):
        self.search = search
        self.prompt_len = prompt_len
        self.visible = visible  # prompt columns that are not padding
        self.path: dict[int, list[int]] = {0: []}  # node -> cache columns of its ancestors and it
        self.nodes_read = 0
        self.rounds = 0


class Engine:
    def __init__(self, model, trie: LabelTrie, batch_size: int = 16):
        self.model, self.trie, self.batch_size = model, trie, batch_size
        self.device = model.device
        self.dtype = next(model.parameters()).dtype
        names = inspect.signature(model.forward).parameters
        self._cache_arg = "cache" if "cache" in names else "past_key_values"  # renamed in 5.x
        self._tokens = torch.as_tensor(trie.token, device=self.device)

    def run(self, prompts: Sequence[Sequence[int]], make_search) -> list[_Row]:
        """Run one fresh search per prompt; `make_search()` builds its state."""
        if not prompts:
            return []
        if any(len(p) == 0 for p in prompts):
            raise ValueError("empty prompt")
        shared = _common_prefix(prompts)
        prefix_cache = None
        if shared:
            prefix_cache = DynamicCache(config=self.model.config)
            ids = torch.tensor([list(prompts[0][:shared])], device=self.device)
            self._forward(ids, None, None, prefix_cache, keep=1)
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        rows: list[_Row | None] = [None] * len(prompts)
        for i in range(0, len(order), self.batch_size):
            idx = order[i : i + self.batch_size]
            done = self._batch([list(prompts[j]) for j in idx], shared, prefix_cache, make_search)
            for j, row in zip(idx, done, strict=True):
                rows[j] = row
        return rows

    @torch.inference_mode()
    def _forward(self, ids, mask, positions, cache, keep: int = 0) -> torch.Tensor:
        return self.model(
            input_ids=ids,
            attention_mask=mask,
            position_ids=positions,
            use_cache=True,
            logits_to_keep=keep,
            **{self._cache_arg: cache},
        ).logits

    def _mask(self, allowed: np.ndarray) -> torch.Tensor:
        """(rows, queries, columns) booleans to the additive mask the model expects."""
        blocked = torch.from_numpy(~allowed).to(self.device)
        mask = torch.zeros(blocked.shape, dtype=self.dtype, device=self.device)
        return mask.masked_fill_(blocked, torch.finfo(self.dtype).min)[:, None]

    def _batch(self, prompts, shared, prefix_cache, make_search) -> list[_Row]:
        n = len(prompts)
        if prefix_cache is None:
            cache = DynamicCache(config=self.model.config)
        else:
            cache = copy.deepcopy(prefix_cache)
            cache.batch_repeat_interleave(n)
        rest = max(len(p) for p in prompts) - shared
        width = shared + rest
        ids = np.zeros((n, rest), dtype=np.int64)
        pos = np.zeros((n, rest), dtype=np.int64)
        real = np.ones((n, width), dtype=bool)
        for r, p in enumerate(prompts):
            pad = width - len(p)
            ids[r, pad:] = p[shared:]
            pos[r, pad:] = np.arange(shared, len(p))
            real[r, shared : shared + pad] = False
        causal = np.tril(np.ones((rest, width), dtype=bool), k=shared)
        allowed = causal[None] & real[:, None]
        # padding may look at itself, so that no attention row is empty
        allowed |= np.eye(rest, width, k=shared, dtype=bool)[None]
        logits = self._forward(
            torch.from_numpy(ids).to(self.device),
            self._mask(allowed),
            torch.from_numpy(pos).to(self.device),
            cache,
            keep=1,
        )
        rows = [_Row(make_search(), len(p), real[r]) for r, p in enumerate(prompts)]
        self._expand([(r, r, 0) for r in range(n)], [([0], 0.0)] * n, rows, logits)

        active, columns = list(range(n)), width
        while True:
            reads = {r: rows[r].search.next_reads() for r in active}
            still = [r for r in active if reads[r]]
            if not still:
                return rows
            if len(still) <= len(active) // 2:  # drop finished texts from the batch
                keep = torch.tensor([active.index(r) for r in still], device=self.device)
                cache.batch_select_indices(keep)
                active = still
            columns = self._read(active, reads, rows, cache, columns)

    def _read(self, active, reads, rows, cache, columns: int) -> int:
        q = max(sum(len(run) for run, _ in reads[r]) for r in active)
        nodes = np.zeros((len(active), q), dtype=np.int64)
        pos = np.zeros((len(active), q), dtype=np.int64)
        allowed = np.zeros((len(active), q, columns + q), dtype=bool)
        allowed |= np.eye(q, columns + q, k=columns, dtype=bool)[None]
        used = np.zeros((len(active), q), dtype=bool)
        want, runs = [], []
        for b, r in enumerate(active):
            row, c = rows[r], 0
            for run, logp in reads[r]:
                first = c
                for node in run:
                    path = [*row.path[int(self.trie.parent[node])], columns + c]
                    row.path[node] = path
                    nodes[b, c] = node
                    pos[b, c] = row.prompt_len + self.trie.depth[node] - 1
                    allowed[b, c, : len(row.visible)] = row.visible
                    allowed[b, c, path] = True
                    used[b, c] = True
                    c += 1
                want.append((b, r, first))
                runs.append((run, logp))
            row.nodes_read += c
            row.rounds += bool(c)
        ids = self._tokens[torch.from_numpy(nodes).to(self.device)]
        ids = ids.masked_fill(~torch.from_numpy(used).to(self.device), 0)
        logits = self._forward(
            ids, self._mask(allowed), torch.from_numpy(pos).to(self.device), cache
        )
        self._expand(want, runs, rows, logits)
        return columns + q

    def _expand(self, want, runs, rows, logits) -> None:
        """Turn logits into child log probabilities and hand them to each search."""
        t = self.trie
        b_idx, q_idx, child = [], [], []
        for (b, _, first), (run, _) in zip(want, runs, strict=True):
            for i, node in enumerate(run):
                kids = np.arange(t.start[node], t.end[node])
                child.append(kids)
                b_idx.append(np.full(len(kids), b))
                q_idx.append(np.full(len(kids), first + i))
        b_t = torch.from_numpy(np.concatenate(b_idx)).to(self.device)
        q_t = torch.from_numpy(np.concatenate(q_idx)).to(self.device)
        tok = self._tokens[torch.from_numpy(np.concatenate(child)).to(self.device)]
        # the full vocabulary is only needed for the normaliser, so do it a slice at a time
        total = torch.cat([x.float().logsumexp(-1) for x in logits.flatten(0, 1).split(256)])
        total = total.view(logits.shape[:2])
        step = (logits[b_t, q_t, tok].float() - total[b_t, q_t]).cpu().double().numpy()
        at = 0
        for (_, r, _), (run, logp) in zip(want, runs, strict=True):
            for i, node in enumerate(run):
                n_kids = t.end[node] - t.start[node]
                values = logp + step[at : at + n_kids]
                at += n_kids
                if i + 1 < len(run):
                    logp = float(values[0])
                else:
                    rows[r].search.expand(node, values)


def _common_prefix(prompts: Sequence[Sequence[int]]) -> int:
    """Tokens every prompt starts with, leaving at least one token of each to read."""
    first, last = min(prompts), max(prompts)
    limit = min(len(p) for p in prompts) - 1
    n = 0
    while n < limit and first[n] == last[n]:
        n += 1
    return n
