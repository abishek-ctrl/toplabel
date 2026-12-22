import json

import numpy as np
import pytest
import torch
from conftest import build
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from toplabel import LabelRanker, cli

LABELS = ["card lost", "card", "card late", "top up", "top up failed", "refund"]
WORDS = "card lost late top up failed refund my is where the money ? hello N/A ... text :".split()


@pytest.fixture(scope="module")
def tokenizer():
    vocab = {w: i for i, w in enumerate(["<unk>", "<end>", *WORDS])}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>", eos_token="<end>")


@pytest.fixture
def ranker(tokenizer):
    return LabelRanker(build("llama", 3), tokenizer, LABELS, "text : {text} ?")


TEXTS = ["where is my card", "the money is late", "refund", "top up my card ?"]


def test_predict_agrees_with_scoring_everything(ranker):
    full = ranker.score_all(TEXTS)
    assert full.shape == (4, 6)
    for pred, row in zip(ranker.predict(TEXTS, top_k=3), full, strict=True):
        assert pred.index == row.argmax() and pred.label == LABELS[row.argmax()]
        assert [s for s, _ in pred.top] == [LABELS[i] for i in np.argsort(-row)[:3]]
        p = np.exp(row - np.logaddexp.reduce(row)).max()
        assert pred.probability[0] - 1e-6 <= p <= pred.probability[1] + 1e-6
        assert not pred.tie


def test_top_k_larger_than_label_count(ranker):
    pred = ranker.predict(TEXTS[:1], top_k=99)[0]
    assert len(pred.top) == len(LABELS)
    assert pred.nodes_read == len(ranker.trie.internal)


def test_prior_changes_scores_but_stays_exact(ranker):
    prior = ranker.label_prior()
    ranker.set_prior(prior, 0.7)
    want = (ranker.score_all(TEXTS) - 0.7 * prior).argmax(1)
    assert [p.index for p in ranker.predict(TEXTS)] == want.tolist()


def test_fit_prior_never_hurts_on_the_tuning_texts(ranker):
    y = [0, 2, 5, 3]
    before = np.mean([p.index == t for p, t in zip(ranker.predict(TEXTS), y, strict=True)])
    accuracy = ranker.fit_prior(TEXTS, y)
    after = np.mean([p.index == t for p, t in zip(ranker.predict(TEXTS), y, strict=True)])
    assert after == max(accuracy.values()) >= before
    with pytest.raises(ValueError, match="same number"):
        ranker.fit_prior(TEXTS, [0])


def test_mean_scoring(tokenizer):
    r = LabelRanker(build("llama", 3), tokenizer, LABELS, scoring="mean")
    want = (r.score_all(TEXTS) / r.trie.length).argmax(1)
    got = r.predict(TEXTS)
    assert [p.index for p in got] == want.tolist()
    assert got[0].probability is None


def test_empty_input_and_bad_arguments(ranker, tokenizer):
    assert ranker.predict([]) == []
    with pytest.raises(ValueError, match="top_k"):
        ranker.predict(TEXTS, top_k=0)
    with pytest.raises(ValueError, match="slot"):
        LabelRanker(ranker.model, tokenizer, LABELS, "no slot")


def test_braces_in_text_are_left_alone(ranker):
    assert ranker.encode("{text} {0}") == ranker.tokenizer("text : {text} {0} ?")["input_ids"]


def test_check_passes_and_catches_a_model_that_ignores_the_mask(ranker):
    assert ranker.check() < 1e-4
    forward = ranker.model.forward

    def broken(*args, attention_mask=None, **kwargs):
        return forward(*args, **kwargs)

    broken.__signature__ = __import__("inspect").signature(forward)
    ranker.model.forward = broken
    with pytest.raises(RuntimeError, match="off by"):
        ranker.check()


def test_cli(ranker, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_load", lambda args: ranker)
    data = tmp_path / "in.jsonl"
    data.write_text("\n".join(json.dumps({"text": t, "label": "refund"}) for t in TEXTS))
    common = ["--model", "m", "--labels", "l", "--input", str(data)]
    assert cli.main(["predict", *common, "--top-k", "2"]) == 0
    lines = [json.loads(s) for s in capsys.readouterr().out.splitlines()]
    assert [x["label"] for x in lines] == [p.label for p in ranker.predict(TEXTS)]
    assert len(lines[0]["top"]) == 2
    assert cli.main(["audit", *common]) == 0
    report = json.loads(capsys.readouterr().out)
    exact, greedy = [p.index for p in ranker.predict(TEXTS)], ranker.greedy(TEXTS)
    assert report["greedy_picks_another_label"] == np.mean(np.array(exact) != np.array(greedy))
    assert report["accuracy_exact"] == np.mean([i == 5 for i in exact])


@pytest.mark.parametrize(
    "content, message",
    [("", "no rows"), ("{", "not valid JSON"), ('{"a": 1}', "text"), ("[1]", "text")],
)
def test_cli_bad_input(tmp_path, content, message):
    f = tmp_path / "x.jsonl"
    f.write_text(content)
    with pytest.raises(SystemExit, match=message):
        cli.read_rows(str(f))


def test_cli_unknown_gold_label():
    with pytest.raises(SystemExit, match="row 1"):
        cli.gold([{"text": "a", "label": "nope"}], LABELS, "f")


def test_half_precision_widens_the_tie_band(tokenizer, ranker):
    assert ranker.noise == 1e-3
    half = LabelRanker(build("llama", 3).to(torch.bfloat16), tokenizer, LABELS, "text : {text} ?")
    assert half.noise == 0.1
    assert half.check() < 0.5
    for p in half.predict(TEXTS):
        assert p.tie == (p.margin < 0.1)
