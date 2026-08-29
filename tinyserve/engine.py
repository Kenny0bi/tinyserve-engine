"""Generation on top of the model: sampling, the prefill/decode split,
INT8 quantization, and speculative decoding.
"""

import time

import numpy as np

from .model import GPT2, softmax


def sample_token(logits, rng, temperature=1.0, top_k=0, top_p=1.0):
    """logits: (vocab,). Returns an int token id."""
    if temperature == 0.0:
        return int(logits.argmax())
    logits = logits / temperature
    if top_k:
        kth = np.partition(logits, -top_k)[-top_k]
        logits = np.where(logits < kth, -np.inf, logits)
    p = softmax(logits)
    if top_p < 1.0:
        order = np.argsort(-p)
        cum = np.cumsum(p[order])
        cutoff = max(1, int(np.searchsorted(cum, top_p) + 1))
        mask = np.full_like(p, 0.0)
        mask[order[:cutoff]] = p[order[:cutoff]]
        p = mask / mask.sum()
    return int(rng.choice(len(p), p=p))


class Engine:
    def __init__(self, model: GPT2):
        self.model = model

    def generate(self, ids, max_new_tokens, temperature=1.0, top_k=0,
                 top_p=1.0, seed=0):
        """Returns (tokens, stats). Prefill and decode timed separately:
        prefill is compute-bound over the whole prompt, decode is one
        token per step against the KV cache."""
        rng = np.random.default_rng(seed)
        cache = self.model.new_cache(1)

        t0 = time.perf_counter()
        logits = self.model.forward(np.array([ids]), cache)[0, -1]
        t_prefill = time.perf_counter() - t0

        out = list(ids)
        t1 = time.perf_counter()
        for _ in range(max_new_tokens):
            nxt = sample_token(logits, rng, temperature, top_k, top_p)
            out.append(nxt)
            logits = self.model.forward(np.array([[nxt]]), cache)[0, -1]
        t_decode = time.perf_counter() - t1

        stats = {
            "prefill_tokens": len(ids), "prefill_s": t_prefill,
            "prefill_tok_s": len(ids) / t_prefill,
            "decode_tokens": max_new_tokens, "decode_s": t_decode,
            "decode_tok_s": max_new_tokens / t_decode,
        }
        return out, stats


# ------------------------------------------------------------- quantization

class Int8Weights:
    """Per-output-channel symmetric INT8 quantization of every matmul weight.

    W (in, out) -> int8 Q plus float32 scale per output column:
    W ~= Q * scale. The matmul runs x @ Q in float32 after a cheap upcast
    (NumPy has no int8 GEMM; the win measured here is memory traffic, and
    the accuracy cost is measured honestly in the benchmarks).
    """

    def __init__(self, weights):
        self.q = {}
        self.blocks_q = []
        for li, block in enumerate(weights["blocks"]):
            bq = {}
            for name in ["attn.w", "proj.w", "fc.w", "mlp_proj.w"]:
                w = block[name]
                scale = np.abs(w).max(axis=0) / 127.0
                scale[scale == 0] = 1.0
                q = np.clip(np.round(w / scale), -127, 127).astype(np.int8)
                bq[name] = (q, scale.astype(np.float32))
            self.blocks_q.append(bq)

    def matmul(self, x, w_orig, name):
        # name like "h3.fc": route to the quantized tensor
        layer, wname = name.split(".", 1)
        q, scale = self.blocks_q[int(layer[1:])][wname + ".w"]
        return (x @ q.astype(np.float32)) * scale

    def bytes_saved(self, weights):
        fp32 = sum(b[n].nbytes for b in weights["blocks"]
                   for n in ["attn.w", "proj.w", "fc.w", "mlp_proj.w"])
        int8 = sum(q.nbytes + s.nbytes for bq in self.blocks_q
                   for q, s in bq.values())
        return fp32, int8


def quantized_model(weights, **kw):
    q = Int8Weights(weights)
    return GPT2(weights, matmul=q.matmul, **kw), q


# ------------------------------------------------------- speculative decoding

def speculative_generate(target: GPT2, draft: GPT2, ids, max_new_tokens,
                         gamma=4, seed=0):
    """Greedy speculative decoding (Leviathan et al. style, argmax variant).

    The draft proposes gamma tokens; the target verifies them in ONE forward
    pass. Accepted prefix stays, the first disagreement is corrected with the
    target's own argmax, both caches roll back to the accepted length.
    Output is provably identical to target-only greedy decoding.
    """
    t_cache = target.new_cache(1)
    d_cache = draft.new_cache(1)
    t_logits = target.forward(np.array([ids]), t_cache)[0, -1]
    draft.forward(np.array([ids]), d_cache)

    out = list(ids)
    accepted = proposed = 0
    steps = 0
    while len(out) - len(ids) < max_new_tokens:
        # draft proposes gamma tokens from its own cache
        proposal = []
        first = int(t_logits.argmax())  # the token the target already fixed
        block = [first]
        d_logits = draft.forward(np.array([[first]]), d_cache)[0, -1]
        for _ in range(gamma):
            nxt = int(d_logits.argmax())
            proposal.append(nxt)
            d_logits = draft.forward(np.array([[nxt]]), d_cache)[0, -1]

        # target verifies first + proposal in one forward
        t_out = target.forward(np.array([block + proposal]), t_cache)[0]
        # t_out[i] predicts the token AFTER (first, proposal[0..i-1])
        n_ok = 0
        for i, tok in enumerate(proposal):
            if int(t_out[i].argmax()) == tok:
                n_ok += 1
            else:
                break
        out.append(first)
        out.extend(proposal[:n_ok])
        proposed += len(proposal)
        accepted += n_ok
        steps += 1

        keep = len(out)  # absolute length accepted so far
        correction_logits = t_out[n_ok]
        # roll back both caches to the accepted history
        t_cache.truncate(keep)
        d_cache.truncate(keep)
        t_logits = correction_logits

    out = out[: len(ids) + max_new_tokens]
    stats = {"accept_rate": accepted / max(1, proposed),
             "target_calls": steps + 1,
             "tokens": len(out) - len(ids)}
    return out, stats
