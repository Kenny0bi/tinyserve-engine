"""A safetensors reader from scratch.

The format is refreshingly simple: 8 bytes of little-endian header length,
then a JSON header mapping tensor names to {dtype, shape, data_offsets},
then the raw tensor bytes. No reason to import a library for that in a
from-scratch project.
"""

import json
import struct
from pathlib import Path

import numpy as np

_DTYPES = {
    "F32": np.float32, "F16": np.float16, "F64": np.float64,
    "I64": np.int64, "I32": np.int32, "U8": np.uint8, "BF16": None,
}


def load_safetensors(path):
    """Return {name: np.ndarray}. Tensors are memory-mapped views upcast on use."""
    raw = np.memmap(path, dtype=np.uint8, mode="r")
    (header_len,) = struct.unpack("<Q", raw[:8].tobytes())
    header = json.loads(raw[8 : 8 + header_len].tobytes())
    base = 8 + header_len
    out = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        dtype = _DTYPES[meta["dtype"]]
        if dtype is None:
            raise NotImplementedError("BF16 needs manual widening")
        lo, hi = meta["data_offsets"]
        buf = raw[base + lo : base + hi]
        out[name] = np.frombuffer(buf, dtype=dtype).reshape(meta["shape"])
    return out


def load_gpt2(path):
    """Load GPT-2 family weights into a clean layer-indexed dict of float32.

    HF's GPT-2 uses Conv1D modules, whose kernels are stored as
    (in_features, out_features): already the orientation we want for x @ W,
    so no transposes, just upcasts and renames.
    """
    st = load_safetensors(path)
    # distilgpt2 ships with a "transformer." prefix on every key; gpt2 doesn't
    st = {k.removeprefix("transformer."): v for k, v in st.items()}
    get = lambda k: np.ascontiguousarray(st[k], dtype=np.float32)
    n_layer = 1 + max(int(k.split(".")[1]) for k in st if k.startswith("h."))
    model = {
        "wte": get("wte.weight"),
        "wpe": get("wpe.weight"),
        "ln_f.g": get("ln_f.weight"), "ln_f.b": get("ln_f.bias"),
        "blocks": [],
    }
    for i in range(n_layer):
        p = f"h.{i}."
        model["blocks"].append({
            "ln_1.g": get(p + "ln_1.weight"), "ln_1.b": get(p + "ln_1.bias"),
            "attn.w": get(p + "attn.c_attn.weight"), "attn.b": get(p + "attn.c_attn.bias"),
            "proj.w": get(p + "attn.c_proj.weight"), "proj.b": get(p + "attn.c_proj.bias"),
            "ln_2.g": get(p + "ln_2.weight"), "ln_2.b": get(p + "ln_2.bias"),
            "fc.w": get(p + "mlp.c_fc.weight"), "fc.b": get(p + "mlp.c_fc.bias"),
            "mlp_proj.w": get(p + "mlp.c_proj.weight"), "mlp_proj.b": get(p + "mlp.c_proj.bias"),
        })
    return model


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    m = load_gpt2(root / "data" / "gpt2.safetensors")
    n = sum(v.size for v in m.values() if isinstance(v, np.ndarray))
    n += sum(t.size for b in m["blocks"] for t in b.values())
    print(f"gpt2: {len(m['blocks'])} layers, {n:,} params loaded")
