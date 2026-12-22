import numpy as np
import pytest

from toplabel import LabelTrie


def test_structure_and_order():
    t = LabelTrie([[5, 6], [5], [5, 6, 7], [9]], terminator=1)
    assert t.n_labels == 4
    for y, node in enumerate(t.leaf_node):
        assert t.leaf[node] == y
    kids = [set(range(t.start[n], t.end[n])) for n in range(len(t))]
    assert all(min(k) > n for n, k in enumerate(kids) if k)
    assert all(t.parent[c] == n for n, k in enumerate(kids) for c in k)
    assert sorted(t.length) == [2, 2, 3, 4]
    assert len(t.internal) == 4  # 5, 5-6, 5-6-7, 9


def test_forced_run_stops_at_a_choice_and_before_a_leaf():
    t = LabelTrie([[2, 3, 4, 5], [2, 3, 4, 6]], terminator=1)
    first = int(t.start[0])
    run = t.forced_run(first)
    assert [int(t.token[n]) for n in run] == [2, 3, 4]
    assert [int(t.token[n]) for n in t.forced_run(int(t.start[run[-1]]))] == [5]


def test_subtree_max():
    t = LabelTrie([[2, 3], [2, 4], [5]], terminator=1)
    m = t.subtree_max(np.array([1.0, 7.0, 3.0]))
    assert m[0] == 7 and m[t.leaf_node].tolist() == [1, 7, 3]
    two = next(n for n in range(1, len(t)) if t.token[n] == 2)
    assert m[two] == 7


@pytest.mark.parametrize(
    "labels, message",
    [([], "at least one"), ([[2], [2]], "same tokens"), ([[]], "no tokens"), ([[2, 1]], "termin")],
)
def test_bad_labels(labels, message):
    with pytest.raises(ValueError, match=message):
        LabelTrie(labels, terminator=1)
