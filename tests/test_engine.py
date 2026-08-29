"""Engine-level guarantees: sampling sanity, INT8 quantization quality,
speculative decoding equivalence.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from tinyserve.engine import Engine, quantized_model, sample_token, speculative_generate
from tinyserve.model import GPT2
from tinyserve.tokenizer import GPT2Tokenizer
from tinyserve.weights import load_gpt2

PROMPT = "In a quiet corner of the observatory, the astronomer"


def test_sampling():
    rng = np.random.default_rng(0)
    logits = np.array([1.0, 2.0, 8.0, 0.5, 7.9])
    assert sample_token(logits, rng, temperature=0.0) == 2
    picks = {sample_token(logits, rng, temperature=1.0, top_k=2) for _ in range(200)}
    assert picks <= {2, 4}, "top_k=2 leaked beyond the top two"
    picks_p = {sample_token(logits, rng, temperature=1.0, top_p=0.5) for _ in range(200)}
    assert picks_p == {2}, "top_p=0.5 should keep only the 0.5-mass head"
    print("  ok  sampling: greedy, top-k, top-p bounds")


def test_speculative_equals_greedy():
    target = GPT2(load_gpt2(ROOT / "data" / "gpt2.safetensors"))
    draft = GPT2(load_gpt2(ROOT / "data" / "distilgpt2.safetensors"))
    tok = GPT2Tokenizer(ROOT / "data")
    ids = tok.encode(PROMPT)

    greedy, _ = Engine(target).generate(ids, 40, temperature=0.0)
    spec, stats = speculative_generate(target, draft, ids, 40, gamma=4)
    assert spec == greedy, (
        f"speculative output diverged from greedy:\n{tok.decode(spec)}\nvs\n{tok.decode(greedy)}"
    )
    print(f"  ok  speculative == target greedy over 40 tokens "
          f"(accept rate {stats['accept_rate']:.0%}, "
          f"{stats['target_calls']} target calls for {stats['tokens']} tokens)")


def test_int8_quality():
    weights = load_gpt2(ROOT / "data" / "gpt2.safetensors")
    fp32 = GPT2(weights)
    q_model, q = quantized_model(weights)
    fp32_bytes, int8_bytes = q.bytes_saved(weights)

    tok = GPT2Tokenizer(ROOT / "data")
    ids = tok.encode(PROMPT)
    a = fp32.forward(np.array([ids]), fp32.new_cache(1))[0, -1]
    b = q_model.forward(np.array([ids]), q_model.new_cache(1))[0, -1]

    # quality gate: same top-1, top-5 heavily overlapping
    top_a, top_b = set(np.argsort(a)[-5:]), set(np.argsort(b)[-5:])
    assert a.argmax() == b.argmax(), "INT8 flipped the argmax on the probe prompt"
    assert len(top_a & top_b) >= 4, f"top-5 overlap too small: {top_a & top_b}"
    print(f"  ok  INT8: matmul weights {fp32_bytes / 1e6:.0f}MB -> "
          f"{int8_bytes / 1e6:.0f}MB, argmax preserved, top-5 overlap "
          f"{len(top_a & top_b)}/5")


if __name__ == "__main__":
    test_sampling()
    test_speculative_equals_greedy()
    test_int8_quality()
    print("all engine tests passed")
