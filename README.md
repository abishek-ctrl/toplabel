# toplabel

**The label an LLM really ranks first, out of hundreds or thousands, without scoring them all.**

When you make an LLM pick from a fixed list (intents, categories, product codes, tool names), the usual way is constrained decoding: at each token, only allow tokens that continue a valid label, and take the most likely one. That is greedy, and greedy is often wrong. It commits to the first token before seeing where it leads. In the tests below it returned a label that the model itself ranks lower in **16% to 93%** of cases.

Scoring every label fixes that but gets slow: 5 seconds a text for 3,007 job titles. toplabel finds the same answer as scoring everything, with a proof that nothing better was skipped, in 0.05 seconds.

```python
from toplabel import LabelRanker

ranker = LabelRanker(model, tokenizer, labels, "What does this customer want?\n\n{text}\n\nIntent:", chat=True)
ranker.check()                        # does this model honour custom attention masks?
p = ranker.predict(["my card never turned up"])[0]
p.label, p.probability, p.margin, p.nodes_read
```

`p.probability` is a guaranteed range for the winner's share among your labels. It can be wide, because the search stops as soon as the winner is certain; `predict(..., prob_tol=0.01)` reads on until it is narrow. With a label correction set, it is the share after the correction. `p.coverage` is a guaranteed range for how likely the model was to answer with *any* of your labels, which is low when the text fits none of them.

## Results

Two small models, four public label sets, held-out texts. "Wrong pick" means not the label with the highest probability under the model, whatever the right answer is.

| labels | model | greedy: wrong pick | beam 16: wrong pick | tree read | accuracy: greedy | exact | exact + correction |
|---|---|---|---|---|---|---|---|
| bank intents (77) | Qwen2.5-0.5B | 75% | 20% | 30.0% | 24% | 28% | 50% |
| assistant intents (150) | Qwen2.5-0.5B | 58% | 6% | 9.1% | 40% | 46% | 57% |
| article categories (219) | Qwen2.5-0.5B | 62% | 4% | 6.1% | 35% | 52% | 59% |
| job titles (3,007) | Qwen2.5-0.5B | 16% | 0% | 0.3% | 79% | 84% | – |
| bank intents (77) | SmolLM2-360M | 66% | 10% | 46.2% | 8% | 22% | 48% |
| assistant intents (150) | SmolLM2-360M | 93% | 19% | 16.2% | 8% | 33% | 55% |
| article categories (219) | SmolLM2-360M | 66% | 13% | 6.9% | 31% | 55% | 66% |
| job titles (3,007) | SmolLM2-360M | 25% | 0% | 0.4% | 69% | 78% | – |

- **Exact means exact.** On all 2,548 texts where every label was also scored by brute force (for the job titles, only the first 24 with each model), the answers agreed, ties included, and the reported ranges always contained the true value.
- **Beam search is not a fix.** Width 16 still picked wrong on up to 20% of texts, and it cannot tell you when. (Its 0% on job titles is from those 24 texts.)
- **Listing the labels in the prompt helps greedy a lot.** With all 77 banking intents in the prompt (Qwen), greedy picked wrong on 19%, beam search of width 4 was always right, and exact search alone was no more accurate than greedy (+1.7 points, 95% interval −1.3 to +4.7). If your list is short enough to put in the prompt, do that first.

### Correcting for favourite labels

A model likes some labels before it has read anything. `ranker.fit_prior(texts, labels)` measures that on blank inputs and uses a small labelled sample (100 texts here) to choose how much of it to subtract. The search stays exact, because the correction goes into the bound. In the six runs that had a tuning sample it added 6 to 26 points on top of exact search. It does need those labels: on the samples, subtracting the full amount was worse than no correction in three of the six runs.

### Speed

Seconds per text, Qwen2.5-0.5B, M1 Pro GPU, machine otherwise idle (`benchmarks/speed.py`). Averages over 48 texts, 16 for the job titles, and 8 for CAPPr.

| labels | toplabel | every label, same engine | [CAPPr](https://github.com/kddubey/cappr) | greedy (often wrong) |
|---|---|---|---|---|
| 77 | **0.055** | 0.103 (1.9x) | 0.522 (9.5x) | 0.019 |
| 150 | **0.030** | 0.134 (4.5x) | 0.881 (29x) | 0.016 |
| 219 | **0.071** | 0.233 (3.3x) | over 7 GB, stopped | 0.046 |
| 3,007 | **0.046** | 5.05 (110x) | over 7 GB, stopped | 0.037 |

"Every label, same engine" is the fairest rival: it also shares prefixes and batches, and got the best of up to six batch sizes. On 77 labels it is only twice as slow. The gap comes from size.

## Should you use this at all?

If you only want the most accurate classifier, probably not with a model this small. An embedding model that picks the nearest label name (bge-small, no training, far cheaper) scored 68, 73, 65 and 96% on the same texts, better than either small LLM here on three of the four sets, corrected where there was a tuning sample, and level with the better one on the fourth.

toplabel is for when an LLM is already doing the job: structured output, routing inside an agent, a prompt that carries instructions an embedding cannot follow, or a fine-tuned model whose real ranking you want to see.

## How it works

1. All labels go into one tree of tokens, so shared beginnings are read once. Each label ends with the end-of-text token, so `card` and `card lost` compete fairly.
2. A label's probability is the product of its tokens' probabilities, so it can only go down along the tree. The probability of the path so far is therefore an upper bound for every label below it.
3. Read the most promising branches first. Stop when the best finished label beats the bound of everything unread. That is the proof.
4. A label correction is added to the bound as the best correction anywhere below that branch, which keeps it an upper bound.
5. Branches from many texts are read in one forward pass. They are appended to a single cache as if they were ordinary tokens, and the attention mask lets each one see only its prompt and its own ancestors.

## Command line

```
toplabel predict --model MODEL --labels labels.txt --input texts.jsonl --chat --template "Intent of: {text}"
toplabel audit   --model MODEL --labels labels.txt --input texts.jsonl     # how often does greedy pick another label?
```

## Limits

- It returns the model's favourite label, not the correct one.
- It needs a Hugging Face causal LM that accepts custom 4D attention masks and positions. Recurrent and most hybrid models do not. `check()` compares the tree pass with plain scoring and raises if they disagree. Tested on Llama, Qwen2 and GPT-2 style models.
- In half precision, scores carry rounding noise of up to about 0.1. `p.tie` is set when the lead is smaller than that.
- Long labels are less likely than short ones by nature. `scoring="mean"` compares per-token averages instead, with its own valid bound.
- It gets slow when the model is unsure everywhere. On the hardest text in these tests it read 68% of the tree, and 93% with a label correction, which loosens the bound.

## Prior work

[SGLang](https://github.com/sgl-project/sglang)'s `gen(..., choices=[...])` also scores every option instead of decoding greedily, with three ways to choose between them. If you already serve with SGLang and have a short list of options, use that. toplabel is for long lists, where scoring every label is slow.

Scoring completions properly instead of decoding greedily is [CAPPr](https://github.com/kddubey/cappr)'s idea; it scores all of them. [arXiv 2611.25289](https://arxiv.org/abs/2611.25289) scores labels over the whole token tree. [BEAVER](https://arxiv.org/abs/2512.05439) uses prefix probabilities as bounds, to verify constraints. Subtracting a label prior is the calibration idea from [Zhao et al. 2021](https://arxiv.org/abs/2102.09690). What is new here is the combination: best-first search with a stopping proof, over many texts and branches in one masked pass, with the correction inside the bound.

## Install and test

```
pip install git+https://github.com/abishek-ctrl/toplabel
uv sync && uv run pytest
```

35 tests, including random label trees checked against brute force on three model types. To repeat the numbers above: `sh benchmarks/fetch.sh`, then `benchmarks/accuracy.py`, `benchmarks/speed.py` and `benchmarks/embed.py`. The raw results are in `benchmarks/results/`, and `benchmarks/summary.py` prints every figure quoted here.

MIT licence.
