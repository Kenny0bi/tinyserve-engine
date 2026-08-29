"""tinyserve's visuals: hand-built SVG from real instrumentation.

Palette: an oscilloscope. Phosphor green for the engine's own traces, amber
for reference lines, red for the things that got fixed or rejected.
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"

BG = "#0a120d"
PANEL = "#101a13"
GRID = "#1d2b22"
INK = "#e2efe6"
FAINT = "#6f8577"
PHOS = "#4ade80"
PHOS_DIM = "#166534"
AMBER = "#fbbf24"
RED = "#f87171"
CYAN = "#38bdf8"

INST = json.loads((ASSETS / "instrument.json").read_text())
BENCH = json.loads((ASSETS / "bench_results.json").read_text())


def header(w, h, title, subtitle):
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
        f'font-family="Menlo, Consolas, monospace">',
        f'<rect width="{w}" height="{h}" fill="{BG}" rx="14"/>',
        f'<text x="46" y="52" fill="{INK}" font-size="21" font-weight="bold">{title}</text>',
        f'<text x="46" y="74" fill="{FAINT}" font-size="12.5" '
        f'font-family="Georgia, serif" font-style="italic">{subtitle}</text>',
    ]


# --------------------------------------------- 1. anatomy of a decode step

def render_anatomy():
    W, H = 1160, 470
    s = header(W, H, "anatomy of one decode step, before and after",
               "the same token, generated twice: profiling found 81% of the "
               "step inside one careless matmul")
    x0, bar_w = 150, 860
    scale = bar_w / 545.0

    before = [("head @ wte.T (non-contiguous, re-transposed every step) · 440ms", 440, RED),
              ("other GEMMs", 88, PHOS_DIM),
              ("", 17, GRID)]
    after_parts = INST["step_breakdown_ms"]
    after = [("QKV", after_parts["attn"], PHOS),
             ("attn proj", after_parts["proj"], PHOS),
             ("MLP fc", after_parts["fc"], PHOS),
             ("MLP proj", after_parts["mlp_proj"], PHOS),
             ("attention + head + rest", after_parts["attention+other"], AMBER)]

    for row, (label, parts, total) in enumerate([
            ("before", before, 545), ("after", after, INST["step_total_ms"])]):
        y = 150 + row * 130
        s.append(f'<text x="{x0 - 14}" y="{y + 26}" fill="{INK}" font-size="14" '
                 f'text-anchor="end">{label}</text>')
        s.append(f'<text x="{x0 - 14}" y="{y + 44}" fill="{FAINT}" font-size="11" '
                 f'text-anchor="end">{total:.0f} ms</text>')
        x = x0
        for name, ms, col in parts:
            wpx = ms * scale
            s.append(f'<rect x="{x:.1f}" y="{y}" width="{max(wpx, 1.5):.1f}" '
                     f'height="40" fill="{col}" rx="3"/>')
            if name and len(name) * 7.0 < wpx:  # label only if it truly fits
                fill = BG if col in (RED, PHOS, AMBER) else INK
                s.append(f'<text x="{x + wpx / 2:.1f}" y="{y + 25}" fill="{fill}" '
                         f'font-size="11.5" text-anchor="middle" font-weight="bold">'
                         f'{name}</text>')
            x += wpx + 2

    # legend for the small after segments
    y = 150 + 130 + 58
    entries = [(f"{n} {v:.0f}ms", c) for n, v, c in after]
    x = x0
    for text, col in entries:
        s.append(f'<rect x="{x}" y="{y}" width="11" height="11" rx="2" fill="{col}"/>')
        s.append(f'<text x="{x + 16}" y="{y + 10}" fill="{INK}" font-size="11">{text}</text>')
        x += 16 + len(text) * 7.2 + 22

    speed = 545 / INST["step_total_ms"]
    s.append(f'<text x="{x0}" y="120" fill="{PHOS}" font-size="13">'
             f'fix: materialize the transposed head once, run every matmul as one '
             f'2D GEMM &#8594; {speed:.1f}x faster steps</text>')
    s.append(f'<text x="{x0}" y="{H - 32}" fill="{FAINT}" font-size="10.5" '
             f'font-family="Georgia, serif" font-style="italic">'
             'after the fix the step is honest compute: the four GEMM families are '
             f'{sum(v for k, v in INST["step_breakdown_ms"].items() if k != "attention+other") / INST["step_total_ms"]:.0%} '
             'of the time, exactly where a transformer should spend it</text>')
    s.append("</svg>")
    (ASSETS / "anatomy.svg").write_text("\n".join(s))
    print("anatomy.svg")


# ------------------------------------------- 2. the speculative economics

def render_speculative():
    measured = {1: 7.86, 2: 9.30, 3: 9.04, 4: 8.16, 6: 9.20}
    tokens_per_block = {1: 60 / 33, 2: 60 / 23, 3: 60 / 20, 4: 60 / 16, 6: 60 / 13}
    plain = 10.63
    t_step = 1000 / plain / 1000  # seconds per plain step
    c = INST["cost_ratio"]
    draft_s = INST["draft_step_ms"] / 1000

    W, H = 1160, 500
    px0, px1, py0, py1 = 110, W - 60, 120, H - 110
    s = header(W, H, "speculative decoding: the trade that refused to pay",
               "distilgpt2 drafts, GPT-2 verifies: 73% of drafted tokens accepted, "
               "and it still loses to plain decoding at every lookahead depth")
    hi = 15.0

    def sy(v):
        return py1 - (py1 - py0) * v / hi

    for v in [5, 10, 15]:
        s.append(f'<line x1="{px0}" y1="{sy(v):.0f}" x2="{px1}" y2="{sy(v):.0f}" '
                 f'stroke="{GRID}" stroke-width="1"/>')
        s.append(f'<text x="{px0 - 10}" y="{sy(v) + 4:.0f}" fill="{FAINT}" '
                 f'font-size="10.5" text-anchor="end">{v}</text>')

    band = (px1 - px0) / len(measured)
    for i, (g, tps) in enumerate(measured.items()):
        cx = px0 + band * (i + 0.5)
        # cost-model prediction: tokens/block over (gamma drafts + one verify)
        pred = tokens_per_block[g] / (g * draft_s + t_step)
        s.append(f'<line x1="{cx - 22:.0f}" y1="{py1}" x2="{cx - 22:.0f}" '
                 f'y2="{sy(tps):.0f}" stroke="{PHOS}" stroke-width="26" '
                 f'stroke-linecap="round" opacity="0.9"/>')
        s.append(f'<text x="{cx - 22:.0f}" y="{sy(tps) - 22:.0f}" fill="{PHOS}" '
                 f'font-size="11" text-anchor="middle">{tps:.1f}</text>')
        s.append(f'<path d="M{cx + 18:.0f},{sy(pred) - 7:.0f} l7,7 l-7,7 l-7,-7 z" '
                 f'fill="{CYAN}"/>')
        s.append(f'<text x="{cx + 18:.0f}" y="{sy(pred) - 14:.0f}" fill="{CYAN}" '
                 f'font-size="10.5" text-anchor="middle">{pred:.1f}</text>')
        s.append(f'<text x="{cx:.0f}" y="{py1 + 24}" fill="{INK}" font-size="12.5" '
                 f'text-anchor="middle">&#947;={g}</text>')

    s.append(f'<line x1="{px0}" y1="{sy(plain):.0f}" x2="{px1}" y2="{sy(plain):.0f}" '
             f'stroke="{AMBER}" stroke-width="2" stroke-dasharray="7 5"/>')
    s.append(f'<text x="{px0 + 4}" y="{sy(plain) + 20:.0f}" fill="{AMBER}" '
             f'font-size="11.5">plain greedy: {plain} tok/s · the bar to beat</text>')

    s.append(f'<text x="{px0}" y="{H - 60}" fill="{FAINT}" font-size="11">'
             f'<tspan fill="{PHOS}">&#9646;</tspan> measured · '
             f'<tspan fill="{CYAN}">&#9670;</tspan> cost model: tokens-per-block / '
             f'(&#947; &#183; {INST["draft_step_ms"]:.0f}ms draft + {1000 / plain:.0f}ms verify)</text>')
    s.append(f'<text x="{px0}" y="{H - 38}" fill="{FAINT}" font-size="10.5" '
             f'font-family="Georgia, serif" font-style="italic">'
             f'the draft costs {c:.0%} of a target step (it kept GPT-2&#8217;s full-width '
             'head), so the arithmetic never clears 1.0x; on a GPU the verify is '
             'parallel and drafts are 10-100x smaller, and the same math flips</text>')
    s.append("</svg>")
    (ASSETS / "speculative.svg").write_text("\n".join(s))
    print("speculative.svg")


# ---------------------------------------------------- 3. the two regimes

def render_twophases():
    W, H = 1160, 460
    s = header(W, H, "one engine, two regimes",
               "prefill devours the prompt in parallel; decode walks one token at "
               "a time against the KV cache")
    # left: the two throughputs
    lx = 120
    prefill = BENCH["mine_prefill_tok_s"]
    decode = BENCH["mine_fp32_decode_tok_s"]
    for i, (name, v, col, note) in enumerate([
            ("prefill", prefill, CYAN, "whole prompt, one batched forward"),
            ("decode", decode, PHOS, "one token per step, KV cache carries the past")]):
        y = 150 + i * 120
        wpx = 380 * v / prefill
        s.append(f'<line x1="{lx}" y1="{y}" x2="{lx + wpx:.0f}" y2="{y}" '
                 f'stroke="{col}" stroke-width="34" stroke-linecap="round"/>')
        s.append(f'<text x="{lx + wpx + 28:.0f}" y="{y + 5}" fill="{col}" '
                 f'font-size="16" font-weight="bold">{v:.0f} tok/s</text>')
        s.append(f'<text x="{lx}" y="{y - 30}" fill="{INK}" font-size="14">{name}</text>')
        s.append(f'<text x="{lx}" y="{y + 42}" fill="{FAINT}" font-size="11">{note}</text>')

    # right: decode speed vs context: every trial shown, median line on top
    rx0, rx1, ry0, ry1 = 640, W - 60, 130, H - 130
    trials = {int(k): v for k, v in INST["ctx_trials"].items()}
    xs = sorted(trials)

    def sx(L):
        return rx0 + (rx1 - rx0) * (np.log10(L) - np.log10(32)) / (np.log10(1000) - np.log10(32))

    def sy(v):
        return ry1 - (ry1 - ry0) * v / 16.0

    s.append(f'<rect x="{rx0 - 20}" y="{ry0 - 24}" width="{rx1 - rx0 + 50}" '
             f'height="{ry1 - ry0 + 60}" fill="{PANEL}" rx="10"/>')
    for L in xs:
        for v in trials[L]:
            s.append(f'<circle cx="{sx(L):.0f}" cy="{sy(v):.0f}" r="3.4" '
                     f'fill="{PHOS}" opacity="0.35"/>')
    meds = {L: float(np.median(trials[L])) for L in xs}
    pts = " ".join(f"{sx(L):.0f},{sy(meds[L]):.0f}" for L in xs)
    s.append(f'<polyline points="{pts}" fill="none" stroke="{PHOS}" stroke-width="2.6"/>')
    for L in xs:
        s.append(f'<circle cx="{sx(L):.0f}" cy="{sy(meds[L]):.0f}" r="4.2" fill="{PHOS}"/>')
        s.append(f'<text x="{sx(L):.0f}" y="{ry1 + 20}" fill="{FAINT}" font-size="10.5" '
                 f'text-anchor="middle">{L}</text>')
    s.append(f'<text x="{rx0}" y="{ry0 - 34}" fill="{INK}" font-size="13">'
             'decode speed vs cached context (log scale)</text>')
    s.append(f'<text x="{rx0}" y="{H - 44}" fill="{FAINT}" font-size="10.5" '
             f'font-family="Georgia, serif" font-style="italic">'
             'four trials per point (faint) with the median line: ~30% slower from '
             'ctx 32 to 128,</text>')
    s.append(f'<text x="{rx0}" y="{H - 28}" fill="{FAINT}" font-size="10.5" '
             f'font-family="Georgia, serif" font-style="italic">'
             'then flat to 1,000: the 50,257-column head GEMM floors the step cost</text>')
    s.append("</svg>")
    (ASSETS / "twophases.svg").write_text("\n".join(s))
    print("twophases.svg")


# ------------------------------------------------- 4. where the noise lives

def render_quantnoise():
    errs = INST["quant_errs"]
    W, H = 1160, 430
    s = header(W, H, "INT8: where the noise lives, and why nothing died",
               "relative quantization error for all 48 matmul weights: 340MB of "
               "fp32 becomes 85MB, and perplexity moves 0.1%")
    kinds = ["attn", "proj", "fc", "mlp_proj"]
    labels = {"attn": "QKV", "proj": "attn proj", "fc": "MLP fc", "mlp_proj": "MLP proj"}
    lo = min(e["rel_err"] for e in errs)
    hi = max(e["rel_err"] for e in errs)
    x0, y0, cw, ch = 190, 120, 74, 44

    for e in errs:
        col_i, row_i = e["layer"], kinds.index(e["matmul"])
        t = (e["rel_err"] - lo) / (hi - lo)
        r, g, b = 74 + int(t * 170), 222 - int(t * 120), 128 - int(t * 60)
        s.append(f'<rect x="{x0 + col_i * cw}" y="{y0 + row_i * ch}" '
                 f'width="{cw - 4}" height="{ch - 4}" rx="5" '
                 f'fill="rgb({r},{g},{b})" opacity="0.88"/>')
        s.append(f'<text x="{x0 + col_i * cw + (cw - 4) / 2}" '
                 f'y="{y0 + row_i * ch + ch / 2 + 3}" fill="{BG}" font-size="9.5" '
                 f'text-anchor="middle" font-weight="bold">{e["rel_err"] * 100:.1f}</text>')
    for row_i, k in enumerate(kinds):
        s.append(f'<text x="{x0 - 12}" y="{y0 + row_i * ch + ch / 2 + 3}" '
                 f'fill="{INK}" font-size="11.5" text-anchor="end">{labels[k]}</text>')
    for col_i in range(12):
        s.append(f'<text x="{x0 + col_i * cw + (cw - 4) / 2}" y="{y0 - 12}" '
                 f'fill="{FAINT}" font-size="10.5" text-anchor="middle">L{col_i}</text>')

    fy = y0 + 4 * ch + 40
    s.append(f'<text x="{x0}" y="{fy}" fill="{INK}" font-size="12">'
             f'cell value = mean |W &#8722; Q&#183;s| / mean |W|, percent &#183; '
             f'green {lo * 100:.1f}% &#8594; red {hi * 100:.1f}%</text>')
    s.append(f'<text x="{x0}" y="{fy + 24}" fill="{PHOS}" font-size="12.5">'
             f'perplexity {BENCH["ppl_fp32"]:.2f} &#8594; {BENCH["ppl_int8"]:.2f} '
             f'(&#8722;0.10%) &#183; weights 340MB &#8594; 85MB &#183; '
             'argmax preserved on every probe</text>')
    s.append(f'<text x="{x0}" y="{fy + 46}" fill="{FAINT}" font-size="10.5" '
             f'font-family="Georgia, serif" font-style="italic">'
             'the MLP output projections quantize hardest, and later layers more '
             'than earlier ones; per-output-channel scales keep even the worst '
             'cell under 2%</text>')
    s.append("</svg>")
    (ASSETS / "quantnoise.svg").write_text("\n".join(s))
    print("quantnoise.svg")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    fns = {"anatomy": render_anatomy, "spec": render_speculative,
           "phases": render_twophases, "quant": render_quantnoise}
    for name, fn in fns.items():
        if which in ("all", name):
            fn()
