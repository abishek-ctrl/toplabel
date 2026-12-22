"""Seconds per text: exact search, whole tree with the same engine, constrained greedy, CAPPr.

Run alone on the machine. The two environments share the texts and prompts through a file,
because CAPPr needs an older Transformers.

usage: speed.py ours MODEL            (toplabel's environment)
       speed.py cappr MODEL           (an environment with cappr and transformers<5)
"""

import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).parent
SETS = {"banking77": 48, "clinc150": 48, "dbpedia219": 48, "esco3007": 16}
which, name = sys.argv[1], sys.argv[2]
short = name.split("/")[-1]
shared = HERE / "cache" / f"prompts_{short}.json"
device = "mps" if torch.backends.mps.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(name)
kw = {"dtype": torch.float32} if which == "ours" else {"torch_dtype": torch.float32}
model = AutoModelForCausalLM.from_pretrained(name, **kw).to(device).eval()
sync = torch.mps.synchronize if device == "mps" else (lambda: None)


def save(task, row):
    """After every set, so that a run that dies later still leaves its results."""
    f = HERE / "results" / f"speed_{short}.json"
    old = json.loads(f.read_text()) if f.exists() else {}
    old.setdefault(task, {}).update(row)
    f.write_text(json.dumps(old, indent=1))


def per_text(f, n, repeats=3):
    """Median of a few runs, after one warm-up."""
    times = []
    for _ in range(repeats + 1):
        sync()
        t = time.perf_counter()
        f()
        sync()
        times.append((time.perf_counter() - t) / n)
    return sorted(times[1:])[repeats // 2]


def ours():
    import tasks

    from toplabel import LabelRanker
    from toplabel.engine import Engine
    from toplabel.search import Exhaustive

    out, prompts = {}, {}
    for task, n in SETS.items():
        labels, rows, template = tasks.load(task, n)
        texts = [t for t, _ in rows]
        r = LabelRanker(model, tok, labels, template, chat=True, batch_size=16)
        prompts[task] = {"labels": labels, "prompts": [tok.decode(r.encode(t)) for t in texts]}
        row = out[task] = {"labels": len(labels), "texts": n}
        row["exact"] = per_text(lambda r=r, t=texts: r.predict(t), n)
        row["greedy"] = per_text(lambda r=r, t=texts: r.greedy(t), n)
        # the whole tree, given the best of several batch and pass sizes
        few = texts if len(labels) < 1000 else texts[:2]
        encoded = [r.encode(t) for t in few]
        tries = {}
        for batch, width in ((1, 256), (1, 512), (4, 64), (4, 128), (8, 64), (16, 32)):
            if batch * len(r.trie.internal) > 16384:
                continue
            e = Engine(model, r.trie, batch)
            f = lambda e=e, w=width, r=r, x=encoded: e.run(x, lambda: Exhaustive(r.trie, w))  # noqa: E731
            tries[f"batch {batch}, {width} nodes"] = per_text(f, len(few), 1)
        row["whole_tree"], row["whole_tree_tries"] = min(tries.values()), tries
        print(task, {k: round(v, 4) for k, v in row.items() if isinstance(v, float)}, flush=True)
        save(task, row)
    shared.parent.mkdir(exist_ok=True)
    shared.write_text(json.dumps(prompts))
    return out


def cappr():
    from cappr.huggingface.classify import predict

    out = {}
    for task, x in json.loads(shared.read_text()).items():
        labels, prompts = x["labels"], x["prompts"]
        n = 8 if len(labels) < 1000 else 1
        tries = {}
        for batch in (8, 32) if len(labels) < 1000 else (32,):
            f = lambda b=batch, p=prompts[:n], c=labels: predict(  # noqa: E731
                p, c, model_and_tokenizer=(model, tok), end_of_prompt="", batch_size=1,
                batch_size_completions=b, show_progress_bar=False,
            )  # fmt: skip
            try:
                tries[f"{batch} labels at a time"] = per_text(f, n, 1)
            except RuntimeError as e:
                if "out of memory" not in str(e):
                    raise
                print(f"{task}, {batch} labels at a time: out of memory", flush=True)
        out[task] = {
            "cappr": min(tries.values(), default=None),
            "cappr_tries": tries,
            "cappr_texts": n,
        }
        print(task, out[task], flush=True)
        save(task, out[task])
    return out


{"ours": ours, "cappr": cappr}[which]()
