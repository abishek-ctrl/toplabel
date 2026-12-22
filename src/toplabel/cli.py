"""Command line: `toplabel predict` and `toplabel audit`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def _load(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .classifier import LabelRanker

    if args.device:
        device = args.device
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    dtype = getattr(torch, args.dtype)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device)
    labels = [s.strip() for s in Path(args.labels).read_text().splitlines() if s.strip()]
    ranker = LabelRanker(
        model,
        tokenizer,
        labels,
        args.template.replace("\\n", "\n"),
        chat=args.chat,
        label_prefix=args.label_prefix,
        scoring=args.scoring,
        batch_size=args.batch_size,
    )
    ranker.check()
    return ranker


def read_rows(path: str) -> list[dict]:
    """One JSON object per line with "text" and an optional "label"."""
    rows = []
    for i, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as e:
            raise SystemExit(f"{path}:{i}: not valid JSON ({e.msg})") from None
        if not isinstance(row, dict) or not isinstance(row.get("text"), str):
            raise SystemExit(f'{path}:{i}: expected an object with a "text" string')
        rows.append(row)
    if not rows:
        raise SystemExit(f"{path}: no rows")
    return rows


def gold(rows: list[dict], labels: list[str], path: str) -> np.ndarray:
    index = {s: i for i, s in enumerate(labels)}
    for i, row in enumerate(rows, 1):
        if row.get("label") not in index:
            raise SystemExit(f"{path}: row {i} has label {row.get('label')!r}, not in the list")
    return np.array([index[row["label"]] for row in rows])


def audit(ranker, texts: list[str], y: np.ndarray | None = None) -> dict:
    """How often ordinary constrained decoding misses the model's own first choice."""
    best = ranker.predict(texts)
    exact = np.array([p.index for p in best])
    greedy = np.array(ranker.greedy(texts))
    out = {
        "texts": len(texts),
        "labels": len(ranker.labels),
        "greedy_picks_another_label": float(np.mean(greedy != exact)),
        "share_of_tree_read": float(
            np.mean([p.nodes_read for p in best]) / max(1, len(ranker.trie.internal))
        ),
        "ties": sum(p.tie for p in best),
    }
    if y is not None:
        out["accuracy_greedy"] = float(np.mean(greedy == y))
        out["accuracy_exact"] = float(np.mean(exact == y))
    out["examples"] = [
        {"text": texts[i][:120], "greedy": ranker.labels[greedy[i]], "exact": best[i].label}
        for i in np.flatnonzero(greedy != exact)[:5]
    ]
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="toplabel", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for name, text in (
        ("predict", "exact best label for each text, as JSON lines"),
        ("audit", "measure how often greedy constrained decoding picks another label"),
    ):
        s = sub.add_parser(name, help=text)
        s.add_argument("--model", required=True)
        s.add_argument("--labels", required=True, help="text file, one label per line")
        s.add_argument("--input", required=True, help='JSON lines with "text", optional "label"')
        s.add_argument("--template", default="{text}", help="prompt with a {text} slot")
        s.add_argument("--chat", action="store_true", help="wrap it in the chat template")
        s.add_argument("--label-prefix", default="", help='e.g. " " when the prompt ends in ":"')
        s.add_argument("--scoring", choices=["sum", "mean"], default="sum")
        s.add_argument("--batch-size", type=int, default=16)
        s.add_argument("--device")
        s.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"])
        s.add_argument("--tune", help="labelled JSON lines, used to fit the prior correction")
    sub.choices["predict"].add_argument("--top-k", type=int, default=1)
    sub.choices["predict"].add_argument("--prob-tol", type=float, default=1.0)
    args = p.parse_args(argv)

    rows = read_rows(args.input)
    ranker = _load(args)
    if args.tune:
        tune = read_rows(args.tune)
        ranker.fit_prior([r["text"] for r in tune], gold(tune, ranker.labels, args.tune))
        print(f"prior strength {ranker.prior_strength:.1f}", file=sys.stderr)
    texts = [r["text"] for r in rows]
    if args.command == "audit":
        y = gold(rows, ranker.labels, args.input) if all("label" in r for r in rows) else None
        print(json.dumps(audit(ranker, texts, y), indent=2, ensure_ascii=False))
        return 0
    for text, pred in zip(texts, ranker.predict(texts, args.top_k, args.prob_tol), strict=True):
        out = {"text": text, "label": pred.label, "score": round(pred.score, 4)}
        if pred.probability:
            out["probability"] = [round(v, 4) for v in pred.probability]
        out |= {"margin": round(pred.margin, 4), "nodes_read": pred.nodes_read}
        if args.top_k > 1:
            out["top"] = [[s, round(v, 4)] for s, v in pred.top]
        print(json.dumps(out, ensure_ascii=False))
    return 0
