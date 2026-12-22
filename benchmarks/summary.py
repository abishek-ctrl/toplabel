"""Turn the saved per-text results into the numbers quoted in the README."""

import json
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).parent / "results"


def gain(a, b, gold, draws=10_000, seed=0):
    """Accuracy of a minus accuracy of b in points, with a paired bootstrap 95% interval."""
    d = (np.array(a) == gold).astype(float) - (np.array(b) == gold)
    at = np.random.default_rng(seed).integers(0, len(d), (draws, len(d)))
    lo, hi = np.percentile(d[at].mean(1), [2.5, 97.5])
    return 100 * d.mean(), 100 * lo, 100 * hi


def main():
    for f in sorted(RESULTS.glob("*.json")):
        r = json.loads(f.read_text())
        if "exact" not in r:
            continue
        gold, exact = np.array(r["gold"]), np.array(r["exact"])
        n_full = len(r["brute"])
        acc = lambda x, gold=gold: 100 * float((np.array(x) == gold[: len(x)]).mean())  # noqa: E731
        print(f"\n{f.stem}: {r['labels']} labels, {len(gold)} texts, {r['tree_nodes']} tree nodes")
        print(f"  exact = brute force on {np.mean(exact[:n_full] == r['brute']):.1%} of {n_full}; "
              f"ties {np.sum(r['ties'])}; scoring check {r['check']:.1e}")  # fmt: skip
        if isinstance(r["ties"], list) and any(r["ties"]):
            clear = ~np.array(r["ties"])[:n_full]
            print(
                f"  leaving ties out: {np.mean((exact[:n_full] == r['brute'])[clear]):.1%} of {clear.sum()}"
            )
        nodes = np.array(r["exact_nodes"]) / r["tree_nodes"]
        print(
            f"  tree read: mean {nodes.mean():.1%}, median {np.median(nodes):.1%}, max {nodes.max():.1%}"
        )
        lost = {
            k: 100 * float((np.array(r[k]) != exact[: len(r[k])]).mean())
            for k in ("greedy", "beam4", "beam8", "beam16")
        }
        print("  not the top label: " + ", ".join(f"{k} {v:.1f}%" for k, v in lost.items()))
        print(f"  accuracy: greedy {acc(r['greedy']):.1f}, exact {acc(exact):.1f}", end="")
        if "prior" in r:
            print(f", exact + prior {acc(r['prior']):.1f} (strength {r['prior_strength']})")
            same = np.mean(np.array(r["prior"]) == r["prior_brute"])
            nodes = np.mean(r["prior_nodes"]) / r["tree_nodes"]
            print(f"  prior = brute force on {same:.1%}; tree read {nodes:.1%}")
            print(
                "  exact + prior vs greedy {:+.1f} [{:+.1f}, {:+.1f}]".format(
                    *gain(r["prior"], r["greedy"], gold)
                )
            )
        else:
            print()
        print(
            "  exact vs greedy {:+.1f} [{:+.1f}, {:+.1f}]".format(*gain(exact, r["greedy"], gold))
        )
        b = np.array(r["bounds"])[:n_full]
        p, c = np.array(r["brute_probability"]), np.array(r["brute_coverage"])
        inside = (
            (b[:, 0] <= p + 1e-4)
            & (p <= b[:, 1] + 1e-4)
            & (b[:, 2] <= c + 1e-4)
            & (c <= b[:, 3] + 1e-4)
        )
        print(f"  true probability and coverage inside the reported bounds: {inside.mean():.1%}")


if __name__ == "__main__":
    main()
