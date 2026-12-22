"""Four public label sets, 77 to 3,007 labels. Files come from `fetch.sh`."""

import json
import random
import re
from pathlib import Path

import pandas as pd

DATA = Path(__file__).parent / "data"


def _names(readme: str) -> list[str]:
    return re.findall(r"'\d+': (\S+)", (DATA / readme).read_text())


def banking77():
    names, d = _names("bank_readme.md"), pd.read_parquet(DATA / "bank_test.parquet")
    labels = [n.replace("_", " ").rstrip("?").lower() for n in names]
    return labels, list(zip(d.text, d.label, strict=True)), "customer message to a bank", "intent"


def clinc150():
    names = _names("clinc_readme.md")[:151]
    d = pd.read_parquet(DATA / "clinc_test.parquet")
    oos = names.index("oos")
    new = {k: j for j, k in enumerate(i for i in range(151) if i != oos)}
    rows = [(t, new[y]) for t, y in zip(d.text, d.intent, strict=True) if y != oos]
    labels = [names[i].replace("_", " ") for i in new]
    return labels, rows, "user request to an assistant", "intent"


def dbpedia219():
    d = pd.read_csv(DATA / "dbp_test.csv")
    names = sorted(d.l3.unique())
    index = {n: i for i, n in enumerate(names)}
    labels = [re.sub(r"(?<=[a-z])(?=[A-Z])", " ", n).lower() for n in names]
    rows = [(" ".join(t.split()[:80]), index[y]) for t, y in zip(d.text, d.l3, strict=True)]
    return labels, rows, "encyclopedia article", "category"


def esco3007():
    index, rows = {}, []
    for line in (DATA / "esco_occ.jsonl").read_text().splitlines():
        x = json.loads(line)
        if x["ESCO_OCCUPATION"] and x["ESCO_DESCRIPTION"]:
            y = index.setdefault(x["ESCO_OCCUPATION"].strip().lower(), len(index))
            rows.append((" ".join(x["ESCO_DESCRIPTION"].split()[:80]), y))
    return list(index), rows, "job description", "occupation title"


TASKS = dict(banking77=banking77, clinc150=clinc150, dbpedia219=dbpedia219, esco3007=esco3007)


def load(name: str, n: int, listed: bool = False):
    """Labels, n sampled (text, gold index) rows, and the prompt template."""
    labels, rows, kind, what = TASKS[name]()
    rows = random.Random(0).sample(rows, min(n, len(rows)))
    options = f"Possible {what}s: {'; '.join(labels)}\n\n" if listed else ""
    template = (
        f"Give the {what} of this {kind} as a short phrase in lowercase. "
        f"Reply with only the {what}.\n\n{options}{kind.capitalize()}: {{text}}\n\n"
        f"{what.capitalize()}:"
    )
    return labels, rows, template
