import random

import pytest
import torch
from transformers import (
    GPT2Config,
    GPT2LMHeadModel,
    LlamaConfig,
    LlamaForCausalLM,
    Qwen2Config,
    Qwen2ForCausalLM,
)

VOCAB = 40
END = 1


def build(kind: str, seed: int = 0):
    torch.manual_seed(seed)
    small = dict(vocab_size=VOCAB, hidden_size=32, intermediate_size=48, num_hidden_layers=2)
    if kind == "gpt2":
        cfg = GPT2Config(vocab_size=VOCAB, n_embd=32, n_layer=2, n_head=4, n_positions=128)
        model = GPT2LMHeadModel(cfg)
    elif kind == "llama":
        cfg = LlamaConfig(**small, num_attention_heads=4, num_key_value_heads=2)
        model = LlamaForCausalLM(cfg)
    else:
        cfg = Qwen2Config(**small, num_attention_heads=4, num_key_value_heads=2)
        model = Qwen2ForCausalLM(cfg)
    with torch.no_grad():  # sharper than a fresh model, so that search has something to prune
        model.get_output_embeddings().weight.mul_(12)
    return model.double().eval()


@pytest.fixture(scope="session", params=["llama", "qwen2", "gpt2"])
def model(request):
    return build(request.param)


@pytest.fixture(scope="session")
def llama():
    return build("llama")


def random_labels(rng: random.Random, n: int, max_len: int = 5) -> list[list[int]]:
    """Few distinct tokens, so labels share prefixes and some are prefixes of others."""
    out = set()
    while len(out) < n:
        out.add(tuple(rng.randrange(2, 8) for _ in range(rng.randint(1, max_len))))
    return [list(x) for x in sorted(out, key=lambda _: rng.random())]


def random_prompts(rng: random.Random, n: int) -> list[list[int]]:
    return [[rng.randrange(2, VOCAB) for _ in range(rng.randint(1, 12))] for _ in range(n)]
