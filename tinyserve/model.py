"""GPT-2 forward pass in NumPy, built for inference: KV cache first-class.

Two paths through the same weights:
- forward(ids): full prefill over a batch of sequences, returns logits and
  the populated KV cache.
- forward_step(ids, cache): one decode step per sequence using the cache,
  O(T) attention against stored keys instead of O(T^2) recompute.
"""

import numpy as np


def layer_norm(x, g, b, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * g + b


def gelu(x):
    # GPT-2's tanh approximation
    return 0.5 * x * (1 + np.tanh(0.7978845608028654 * (x + 0.044715 * x**3)))


def softmax(x, axis=-1):
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


class KVCache:
    """Per-layer key/value tensors, preallocated to max length."""

    def __init__(self, batch, n_layer, n_head, head_dim, max_len):
        shape = (n_layer, batch, n_head, max_len, head_dim)
        self.k = np.zeros(shape, dtype=np.float32)
        self.v = np.zeros(shape, dtype=np.float32)
        self.len = 0

    def append(self, layer, k_new, v_new):
        t = k_new.shape[2]
        self.k[layer, :, :, self.len : self.len + t] = k_new
        self.v[layer, :, :, self.len : self.len + t] = v_new

    def advance(self, t):
        self.len += t

    def view(self, layer, upto):
        return self.k[layer, :, :, :upto], self.v[layer, :, :, :upto]

    def truncate(self, new_len):
        """Roll back speculative tokens that the target model rejected."""
        self.len = new_len


class GPT2:
    def __init__(self, weights, n_head=12, max_len=1024, matmul=None):
        self.w = weights
        self.n_head = n_head
        self.n_layer = len(weights["blocks"])
        self.dim = weights["wte"].shape[1]
        self.head_dim = self.dim // n_head
        self.max_len = max_len
        # The head is the embedding transposed. Materialize it contiguous ONCE:
        # transposing per step made the head matmul a strided 154MB walk that
        # missed BLAS entirely and cost ~440ms of a 545ms decode step.
        self.wte_T = np.ascontiguousarray(weights["wte"].T)
        # injection point: quantized engines swap in their own matmul
        self.matmul = matmul or self._matmul2d

    @staticmethod
    def _matmul2d(x, w, name):
        # collapse (B, T, C) to 2D so NumPy dispatches a single fast GEMM
        B, T, C = x.shape
        return (x.reshape(B * T, C) @ w).reshape(B, T, -1)

    def new_cache(self, batch):
        return KVCache(batch, self.n_layer, self.n_head, self.head_dim, self.max_len)

    def _attn(self, x, block, li, cache, pos0):
        B, T, C = x.shape
        H, hd = self.n_head, self.head_dim
        qkv = self.matmul(x, block["attn.w"], f"h{li}.attn") + block["attn.b"]
        q, k, v = np.split(qkv, 3, axis=-1)
        q = q.reshape(B, T, H, hd).transpose(0, 2, 1, 3)
        k = k.reshape(B, T, H, hd).transpose(0, 2, 1, 3)
        v = v.reshape(B, T, H, hd).transpose(0, 2, 1, 3)

        cache.append(li, k, v)
        k_all, v_all = cache.view(li, cache.len + T)
        S = k_all.shape[2]  # total sequence length attended over

        att = q @ k_all.swapaxes(-1, -2) / np.sqrt(hd)  # (B, H, T, S)
        if T > 1:
            # causal mask: query at position pos0+i sees keys <= pos0+i.
            # A single decode step (T=1) sees every cached key, so no mask.
            q_pos = pos0 + np.arange(T)[:, None]
            k_pos = np.arange(S)[None, :]
            att = np.where(k_pos <= q_pos, att, -1e9)
        att = softmax(att)
        out = (att @ v_all).transpose(0, 2, 1, 3).reshape(B, T, C)
        return self.matmul(out, block["proj.w"], f"h{li}.proj") + block["proj.b"]

    def _block(self, x, block, li, cache, pos0):
        x = x + self._attn(layer_norm(x, block["ln_1.g"], block["ln_1.b"]),
                           block, li, cache, pos0)
        h = gelu(self.matmul(layer_norm(x, block["ln_2.g"], block["ln_2.b"]),
                             block["fc.w"], f"h{li}.fc") + block["fc.b"])
        return x + self.matmul(h, block["mlp_proj.w"], f"h{li}.mlp_proj") + block["mlp_proj.b"]

    def forward(self, ids, cache):
        """ids: (B, T) int array appended after cache.len positions."""
        ids = np.atleast_2d(ids)
        B, T = ids.shape
        pos0 = cache.len
        if pos0 + T > self.max_len:
            raise ValueError(
                f"context overflow: {pos0} cached + {T} new > {self.max_len} "
                "positions (GPT-2's learned positional embedding is the hard limit)"
            )
        x = self.w["wte"][ids] + self.w["wpe"][pos0 : pos0 + T]
        for li, block in enumerate(self.w["blocks"]):
            x = self._block(x, block, li, cache, pos0)
        cache.advance(T)
        x = layer_norm(x, self.w["ln_f.g"], self.w["ln_f.b"])
        return self._matmul2d(x, self.wte_T, "head")  # (B, T, vocab)
