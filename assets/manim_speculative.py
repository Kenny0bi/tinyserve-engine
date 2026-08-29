"""Speculative decoding: the bet, the verify, and the arithmetic that decides.

A draft model proposes gamma cheap tokens, the target checks them all in one
forward pass, and the accepted prefix ships. The payoff formula then gets the
measured numbers from THIS repo plugged in, and honestly reports the verdict:
on this CPU, with this draft, the trade loses.

    manim -qh --format=mp4 assets/manim_speculative.py SpeculativeBet
"""

from manim import (
    config, Scene, VGroup, Rectangle, Text, MathTex, FadeIn, FadeOut,
    Create, Transform, LaggedStart, Indicate, SurroundingRectangle,
    RIGHT, LEFT, UP, DOWN,
)

BG = "#0a120d"
INK = "#e2efe6"
FAINT = "#6f8577"
PHOS = "#4ade80"
AMBER = "#fbbf24"
RED = "#f87171"
CYAN = "#38bdf8"

config.background_color = BG
MONO = "Menlo"


def chip(word, color, w=1.45):
    box = Rectangle(width=w, height=0.62, color=color, stroke_width=2.5,
                    fill_color=BG, fill_opacity=1.0)
    label = Text(word, font=MONO, font_size=17, color=color).move_to(box)
    return VGroup(box, label)


def recolor(chip_group, color):
    """Restroke the box and recolor the word without flooding the fill."""
    return [chip_group[0].animate.set_stroke(color=color),
            chip_group[1].animate.set_color(color)]


class SpeculativeBet(Scene):
    def construct(self):
        title = Text("speculative decoding: a bet, then an audit",
                     font=MONO, font_size=26, color=INK).to_edge(UP, buff=0.45)
        self.play(FadeIn(title, shift=DOWN * 0.2), run_time=0.8)

        # the committed prefix
        prefix = VGroup(chip("The", INK), chip("engine", INK)).arrange(RIGHT, buff=0.12)
        prefix.shift(LEFT * 4.1 + UP * 1.1)
        pl = Text("committed", font=MONO, font_size=15, color=FAINT).next_to(prefix, UP, buff=0.18)
        self.play(FadeIn(prefix), FadeIn(pl), run_time=0.7)

        # draft proposes gamma=4 cheap guesses
        words = ["runs", "very", "fast", "tonight"]
        drafts = VGroup(*[chip(w, CYAN) for w in words]).arrange(RIGHT, buff=0.12)
        drafts.next_to(prefix, RIGHT, buff=0.25)
        dl = Text("draft model: 4 guesses at 58 ms each", font=MONO,
                  font_size=15, color=CYAN).next_to(drafts, UP, buff=0.18)
        self.play(LaggedStart(*[FadeIn(c, shift=DOWN * 0.25) for c in drafts],
                              lag_ratio=0.25), FadeIn(dl), run_time=1.6)

        # target audits all four in ONE forward pass
        audit = SurroundingRectangle(drafts, color=AMBER, buff=0.14, stroke_width=3)
        al = Text("target model: audits all four in ONE forward pass (94 ms)",
                  font=MONO, font_size=15, color=AMBER).next_to(audit, DOWN, buff=0.62)
        self.play(Create(audit), FadeIn(al), run_time=1.0)
        self.wait(0.4)

        # verdicts: accept, accept, reject at "fast"
        for i, ok in enumerate([True, True, False]):
            mark = Text("ok" if ok else "no", font=MONO, font_size=15,
                        color=PHOS if ok else RED)
            mark.next_to(drafts[i], DOWN, buff=0.3)
            self.play(*recolor(drafts[i], PHOS if ok else RED),
                      FadeIn(mark), run_time=0.5)
            if not ok:
                self.play(*recolor(drafts[3], FAINT),
                          drafts[3].animate.set_opacity(0.35), run_time=0.4)
                break
        note = Text("two tokens ship for free; the reject burns the rest of the bet",
                    font=MONO, font_size=16, color=INK).shift(DOWN * 0.6)
        self.play(FadeIn(note), run_time=0.7)
        self.wait(0.8)

        # the economics
        self.play(FadeOut(audit), FadeOut(al), FadeOut(note), run_time=0.5)
        formula = MathTex(
            r"\text{speedup} \;=\; \frac{1 + \mathbb{E}[\text{accepted}]}"
            r"{\gamma \cdot c \;+\; 1}",
            font_size=40, color=INK,
        ).shift(DOWN * 1.3)
        cdef = MathTex(r"c = \frac{\text{draft step}}{\text{target step}}",
                       font_size=30, color=FAINT).next_to(formula, RIGHT, buff=0.9)
        self.play(FadeIn(formula), FadeIn(cdef), run_time=1.0)
        self.wait(0.6)

        plugged = MathTex(
            r"\frac{1 + 2.75}{4 \cdot 0.53 + 1} \;=\; 1.20",
            font_size=40, color=AMBER,
        ).move_to(formula)
        paper = Text("measured accept rates say the bet should barely pay...",
                     font=MONO, font_size=16, color=AMBER).shift(DOWN * 2.35)
        self.play(Transform(formula, plugged), FadeIn(paper), run_time=1.0)
        self.wait(0.8)
        verdict = Text("measured end to end: 0.77x. the CPU audit is not free",
                       font=MONO, font_size=17, color=RED).shift(DOWN * 2.35)
        self.play(Transform(paper, verdict), run_time=0.9)
        self.wait(0.6)

        flip = Text("on a GPU the audit is parallel and drafts are 10-100x smaller: c collapses, the bet pays",
                    font=MONO, font_size=15, color=PHOS).shift(DOWN * 2.95)
        self.play(FadeIn(flip), run_time=0.7)
        self.wait(1.8)
