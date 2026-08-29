# tinyserve-engine

An LLM inference engine written from scratch in NumPy that loads real GPT-2
weights and generates text you can verify against HuggingFace token for
token: KV cache, top-k/top-p sampling, INT8 quantization, speculative
decoding, and a profiling war story with a 6x ending. The safetensors parser
is 40 lines of struct-and-JSON, mine. The tokenizer is GPT-2's BPE,
reimplemented from the published vocab and merges, byte-exact against HF's.
This is the problem domain vLLM lives in, hand-built at laptop scale, with
every claim measured.

![Anatomy of a decode step](assets/anatomy.svg)

## Correct first, fast second

Everything sits on three parity proofs against `transformers`
([tests/test_parity.py](tests/test_parity.py)):

- **Tokenizer**: my BPE agrees with HF's GPT2Tokenizer on every adversarial
  string I could think of (tabs, unicode, emoji, contractions, empty input),
  ids and roundtrips both.
- **Logits**: my forward pass matches GPT2LMHeadModel to a max absolute
  difference of **1.07e-4** with identical argmax at every position.
- **KV cache**: decoding token by token against the cache reproduces the
  full-sequence forward to 1.22e-4, argmax identical at every position. The
  cached path reduces attention in a different order, so bit-equality is not
  the right target; argmax-equality everywhere is.

And the one that matters most: greedy generation produces **the same 60
tokens HF produces**, token for token, before any of the performance work.

## The 6x that was hiding in one line

First benchmark: HuggingFace decoded at 22 tokens/sec and my engine at 1.91.
Profiling ten decode steps found 440 of every 545 milliseconds inside a
single line: `x @ wte.T`, the weight-tied head. Transposing a 154MB matrix
produces a non-contiguous view, and doing it fresh every step sent NumPy down
a strided slow path instead of BLAS. Materializing the transpose once at load
time, plus collapsing every matmul to 2D so it dispatches as a single GEMM,
took a step from 545ms to 123ms and decode from 1.91 to **11.36 tok/s**. The
chart above is the before and after; the remaining gap to HF's 22 tok/s is
C++ autograd-free kernels versus a Python interpreter, and I'll take 1.9x
distance from PyTorch for 300 lines of NumPy.

![Two regimes](assets/twophases.svg)

Prefill runs at 108 tok/s (whole prompt, one batched GEMM per matmul), decode
at ~11 (one token per step). Decode cost is nearly flat in context length:
attention over 1,000 cached keys is a rounding error next to the
50,257-column output head at GPT-2 scale. That is also why the engine raises
a clean context-overflow error at position 1024 instead of a shape error
three layers deep (I know because I hit the shape error first).

## INT8: a quarter of the memory, a tenth of a percent of the quality

Per-output-channel symmetric quantization of all 48 matmul weights
([tinyserve/engine.py](tinyserve/engine.py)), injected through the engine's
matmul seam so the fp32 and INT8 paths share every other line of code:

![Where the quantization noise lives](assets/quantnoise.svg)

340MB of weights become 85MB. Perplexity on 2,048 tokens of held-out Austen:
57.009 fp32 versus 56.950 INT8, a 0.10% change (downward, which is noise, not
magic). The heat map shows where the rounding actually lands: the MLP output
projections take the most error, later layers more than earlier, and none of
it survives softmax with per-channel scales holding the worst cell under 2%.

## Speculative decoding: the trade that refused to pay

The marquee technique ([Leviathan et al. 2022, arXiv:2211.17192](https://arxiv.org/abs/2211.17192)), implemented exactly (greedy variant): distilgpt2
proposes gamma tokens, GPT-2 audits them in one forward pass, both KV caches
roll back past the first rejection. The test suite proves the output is
token-identical to target-only greedy decoding, always.

Then I measured it:

![Speculative economics](assets/speculative.svg)

73% of drafted tokens get accepted, and it still loses to plain decoding at
every gamma. The arithmetic is unforgiving: a distilgpt2 step costs 53% of a
GPT-2 step on this CPU (it kept the full 50,257-wide head, and the head is
where the milliseconds are), the verify pass is not free, and Python taxes
every draft step. The idealized formula says gamma=4 should squeak out 1.2x;
end to end it delivers 0.77x. On a GPU the audit runs in parallel and drafts
are 10-100x smaller, so the same arithmetic flips positive, which is why the
technique is everywhere in production and nowhere in this benchmark table.
Negative results with a cost model are still results.

![Speculative decoding animated](assets/speculative.gif)

(The animation walks the bet, the audit, and the formula with this repo's
measured numbers. Source: [assets/manim_speculative.py](assets/manim_speculative.py),
video: [assets/speculative.mp4](assets/speculative.mp4).)

## Scoreboard

| configuration | decode tok/s | notes |
|---|---|---|
| HuggingFace transformers (torch 2.2, CPU) | 21.9 | the reference |
| tinyserve fp32, first working version | 1.91 | the lesson |
| tinyserve fp32, after profiling | **11.36** | greedy output identical to HF |
| tinyserve INT8 | 10.44 | 85MB of weights, ppl +0.1% |
| tinyserve speculative (distilgpt2, best gamma) | 9.30 | correct, and not worth it here |

Prefill: 108 tok/s. All numbers from [benchmarks/bench.py](benchmarks/bench.py)
on a 2014 quad-core i7, reproducible with one command.

## Running it

```bash
pip install numpy regex                       # the engine needs only these
sh data/get_weights.sh                        # GPT-2 + distilgpt2 safetensors, tokenizer files
python tinyserve/weights.py                   # sanity: 124,439,808 params

pip install "transformers==4.44.2" torch      # only to verify me against HF
python tests/test_parity.py
python tests/test_engine.py
python benchmarks/bench.py
```

## Where this sits

Third in the from-scratch ML systems series, after
[ember](https://github.com/Kenny0bi/ember) (the autograd engine) and
[forge-lm](https://github.com/Kenny0bi/forge-lm) (pretraining and scaling).
This one is the serving side: the same transformer arithmetic, rebuilt around
the questions that matter at inference time, where the milliseconds go, what
quantization actually costs, and when the clever trick is worth it.
