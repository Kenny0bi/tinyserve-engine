"""The honest scoreboard: tinyserve vs HuggingFace transformers, same
machine, same weights, same prompts.

Measures:
- decode tokens/sec: HF baseline, mine fp32, mine INT8, mine speculative
- prefill tokens/sec (mine)
- perplexity on real held-out text: fp32 vs INT8, plus HF as reference
"""

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from tinyserve.engine import Engine, quantized_model, speculative_generate
from tinyserve.model import GPT2, softmax
from tinyserve.tokenizer import GPT2Tokenizer
from tinyserve.weights import load_gpt2

PROMPT = ("The history of computing is a history of layers: each generation "
          "builds machinery so the next can forget it exists. First came")
NEW_TOKENS = 60


def bench_hf(ids):
    import torch
    from transformers import GPT2LMHeadModel
    model = GPT2LMHeadModel.from_pretrained("gpt2").eval()
    torch.set_num_threads(4)
    x = torch.tensor([ids])
    with torch.no_grad():
        model(x[:, :4])  # warmup
        t0 = time.perf_counter()
        out = model.generate(x, max_new_tokens=NEW_TOKENS, do_sample=False,
                             pad_token_id=50256)
        dt = time.perf_counter() - t0
    return NEW_TOKENS / dt, out[0].tolist()


def perplexity(model, ids, block=512):
    """Exact next-token NLL over a token sequence."""
    nll, count = 0.0, 0
    for start in range(0, len(ids) - block, block):
        chunk = ids[start : start + block + 1]
        cache = model.new_cache(1)
        logits = model.forward(np.array([chunk[:-1]]), cache)[0]
        p = softmax(logits)
        targets = np.array(chunk[1:])
        nll -= np.log(p[np.arange(len(targets)), targets] + 1e-12).sum()
        count += len(targets)
    return float(np.exp(nll / count))


def main():
    tok = GPT2Tokenizer(ROOT / "data")
    ids = tok.encode(PROMPT)
    weights = load_gpt2(ROOT / "data" / "gpt2.safetensors")
    fp32 = GPT2(weights)
    q_model, _ = quantized_model(weights)
    draft = GPT2(load_gpt2(ROOT / "data" / "distilgpt2.safetensors"))

    results = {}

    hf_tps, hf_out = bench_hf(ids)
    results["hf_decode_tok_s"] = round(hf_tps, 2)
    print(f"HF transformers greedy decode: {hf_tps:.2f} tok/s")

    mine_out, stats = Engine(fp32).generate(ids, NEW_TOKENS, temperature=0.0)
    results["mine_fp32_decode_tok_s"] = round(stats["decode_tok_s"], 2)
    results["mine_prefill_tok_s"] = round(stats["prefill_tok_s"], 2)
    print(f"tinyserve fp32: prefill {stats['prefill_tok_s']:.0f} tok/s, "
          f"decode {stats['decode_tok_s']:.2f} tok/s")
    assert mine_out == hf_out, "greedy outputs diverge from HF!"
    print("  (greedy output identical to HF, token for token)")

    _, qstats = Engine(q_model).generate(ids, NEW_TOKENS, temperature=0.0)
    results["mine_int8_decode_tok_s"] = round(qstats["decode_tok_s"], 2)
    print(f"tinyserve INT8: decode {qstats['decode_tok_s']:.2f} tok/s")

    t0 = time.perf_counter()
    spec_out, sstats = speculative_generate(fp32, draft, ids, NEW_TOKENS, gamma=4)
    spec_tps = NEW_TOKENS / (time.perf_counter() - t0)
    results["mine_spec_decode_tok_s"] = round(spec_tps, 2)
    results["spec_accept_rate"] = round(sstats["accept_rate"], 3)
    assert spec_out == mine_out, "speculative output diverged"
    print(f"tinyserve speculative (distilgpt2 draft): {spec_tps:.2f} tok/s, "
          f"accept rate {sstats['accept_rate']:.0%}")

    text = (ROOT / "data" / "eval_text.txt").read_text()[10000:60000]
    eval_ids = tok.encode(text)[:2048 + 1]
    ppl_fp32 = perplexity(fp32, eval_ids)
    ppl_int8 = perplexity(q_model, eval_ids)
    results["ppl_fp32"] = round(ppl_fp32, 3)
    results["ppl_int8"] = round(ppl_int8, 3)
    print(f"perplexity over {len(eval_ids) - 1} tokens: "
          f"fp32 {ppl_fp32:.3f}, INT8 {ppl_int8:.3f} "
          f"(+{(ppl_int8 / ppl_fp32 - 1) * 100:.2f}%)")

    (ROOT / "assets" / "bench_results.json").write_text(json.dumps(results, indent=2))
    print("saved assets/bench_results.json")


if __name__ == "__main__":
    main()
