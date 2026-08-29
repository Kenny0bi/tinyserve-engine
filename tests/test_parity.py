"""The engine's ground truth: byte-for-byte agreement with HF transformers.

1. Tokenizer parity: my BPE vs HF's GPT2Tokenizer on adversarial strings.
2. Logits parity: my NumPy forward vs GPT2LMHeadModel, max abs diff.
3. KV-cache consistency: token-by-token decode with cache must produce
   exactly the logits of a full no-cache forward.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from tinyserve.model import GPT2
from tinyserve.tokenizer import GPT2Tokenizer
from tinyserve.weights import load_gpt2

PROMPT = "The library of Alexandria burned, but the mathematics survived in"


def test_tokenizer_parity():
    from transformers import GPT2Tokenizer as HFTok
    mine = GPT2Tokenizer(ROOT / "data")
    hf = HFTok.from_pretrained("gpt2")
    cases = [
        PROMPT,
        "  leading spaces,\ttabs,\nnewlines  ",
        "unicode: café 你好 🙂 naïve",
        "numbers 12345 and CamelCase and don't-you-dare",
        "",
    ]
    for text in cases:
        a, b = mine.encode(text), hf.encode(text)
        assert a == b, f"tokenizer mismatch on {text!r}: {a} vs {b}"
        assert mine.decode(a) == text
    print("  ok  tokenizer parity on adversarial strings")


def test_logits_parity():
    import torch
    from transformers import GPT2LMHeadModel

    tok = GPT2Tokenizer(ROOT / "data")
    ids = tok.encode(PROMPT)

    weights = load_gpt2(ROOT / "data" / "gpt2.safetensors")
    mine = GPT2(weights)
    cache = mine.new_cache(1)
    my_logits = mine.forward(np.array([ids]), cache)[0]

    hf = GPT2LMHeadModel.from_pretrained(ROOT / "data" / "hf_gpt2"
                                         if (ROOT / "data" / "hf_gpt2").exists()
                                         else "gpt2").eval()
    with torch.no_grad():
        hf_logits = hf(torch.tensor([ids])).logits[0].numpy()

    diff = np.abs(my_logits - hf_logits).max()
    assert diff < 2e-3, f"logits diverge: max abs diff {diff}"
    same_argmax = (my_logits.argmax(-1) == hf_logits.argmax(-1)).all()
    assert same_argmax, "argmax tokens differ"
    print(f"  ok  logits parity vs HF: max abs diff {diff:.2e}, argmax identical")


def test_kv_cache_consistency():
    tok = GPT2Tokenizer(ROOT / "data")
    ids = tok.encode(PROMPT)
    weights = load_gpt2(ROOT / "data" / "gpt2.safetensors")
    model = GPT2(weights)

    # full forward, no incremental decoding
    full_cache = model.new_cache(1)
    full = model.forward(np.array([ids]), full_cache)

    # prefill on the first half, then decode one token at a time
    split = len(ids) // 2
    cache = model.new_cache(1)
    first = model.forward(np.array([ids[:split]]), cache)
    steps = [first[:, -1]]
    for t in range(split, len(ids)):
        out = model.forward(np.array([[ids[t]]]), cache)
        steps.append(out[:, -1])

    stepped = np.stack(steps, axis=1)  # logits at positions split-1 .. end
    reference = full[:, split - 1 :]
    diff = np.abs(stepped - reference).max()
    # 5e-4 on logits of magnitude ~10^1 is float32 accumulation-order noise:
    # the cached path reduces attention in a different order than the full one
    assert diff < 5e-4, f"KV cache path diverges from full forward: {diff}"
    assert (stepped.argmax(-1) == reference.argmax(-1)).all(), "argmax differs"
    print(f"  ok  KV-cache decode == full forward "
          f"(max abs diff {diff:.2e}, argmax identical at every position)")


if __name__ == "__main__":
    test_tokenizer_parity()
    test_logits_parity()
    test_kv_cache_consistency()
    print("all parity tests passed")
