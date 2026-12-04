#!/usr/bin/env python3
"""Build the three README charts from bench/results/*.json (1600x900 PNG, dark theme).

Usage: python3 charts/make_charts.py        (needs matplotlib)

Speeds and TTFTs are read from the JSON. The KV-cache figures are not in the JSON: they are
vLLM's own boot log numbers, copied from the A/B table in README.md (KV_* constants below).
"""
import json
import os
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "bench", "results")

BG = "#1B1C1F"
PANEL = "#222327"
TEXT = "#EDEDED"
MUTED = "#9C9C9C"
GRID = "#34363B"
NEUTRAL = "#8E939B"  # SPEED / not-chosen
ACCENT = "#C8FF2E"   # Tech2Wild lime: CONTEXT / chosen
FOOT = ("2026-12-03 · one DGX Spark (GB10) · vllm/vllm-openai:qwen4 (vLLM 0.1.dev26393+gf247de72b) · "
        "Qwen/Qwen4-35B-A3B-FP8 · @tonyd2wild")

# From vLLM's boot log, SPEED vs CONTEXT A/B at util 0.68 (README A/B table).
KV_SPEED_TOKENS, KV_CONTEXT_TOKENS = 596_285, 3_145_728
KV_SPEED_GIB, KV_CONTEXT_GIB = 7.84, 40.4
CONC_SPEED, CONC_CONTEXT = 2.27, 12.0
CONSUMED_SPEED_GIB, CONSUMED_CONTEXT_GIB = 73.27, 40.71

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 13, "text.color": TEXT,
    "axes.facecolor": PANEL, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "figure.facecolor": BG,
    "savefig.facecolor": BG, "axes.titleweight": "bold", "axes.titlesize": 15,
    "axes.titlelocation": "left", "axes.titlecolor": TEXT, "axes.titlepad": 12,
})


def load(name):
    with open(os.path.join(RES, name)) as f:
        return json.load(f)


def style(ax, ymax):
    ax.set_ylim(0, ymax)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)


def header(fig, title, sub):
    fig.text(0.035, 0.945, title, fontsize=24, fontweight="bold", color=TEXT, va="top")
    fig.text(0.035, 0.875, sub, fontsize=13.5, color=MUTED, va="top")
    fig.text(0.035, 0.025, FOOT, fontsize=11, color=MUTED)


def save(fig, name):
    out = os.path.join(HERE, name)
    fig.savefig(out, dpi=100)
    plt.close(fig)
    print("wrote", out)


def chart_speed():
    sp, cx = load("ab_speed.json"), load("ab_context.json")
    single = (sp["single_decode_tok_s"]["mean"], cx["single_decode_tok_s"]["mean"])
    agg = (sp["x4"]["aggregate_tok_s"], cx["x4"]["aggregate_tok_s"])
    ttft = (sp["ttft_8k_cold"]["ttft_s"], cx["ttft_8k_cold"]["ttft_s"])
    assert sp["ttft_8k_cold"]["dropped_caches"] and cx["ttft_8k_cold"]["dropped_caches"]
    d_single = (single[1] / single[0] - 1) * 100
    d_agg = (agg[1] / agg[0] - 1) * 100
    d_ttft_ms = (ttft[1] - ttft[0]) * 1000

    fig = plt.figure(figsize=(16, 9))
    header(fig, "Qwen 4 35B-A3B on one DGX Spark: SPEED vs CONTEXT",
           "SPEED = n-gram (Engram) table in RAM.  CONTEXT = table read from the SSD.  Everything else identical:\n"
           "util 0.68, 256K context, MTP=1, fp8 KV, 512-token outputs, thinking off.  Same speed, within ~1.5%.")
    labels = ["SPEED\ntable in RAM", "CONTEXT\ntable on SSD"]
    panels = [
        ("Single stream, tok/s (mean of 3)", single, "{:.2f}", 50, f"{d_single:+.1f}%"),
        ("4 streams, aggregate tok/s", agg, "{:.1f}", 120, f"{d_agg:+.1f}%"),
        ("TTFT, ~9K-token prompt, cold (s)\nlower is better", ttft, "{:.3f} s", 2.8, f"{d_ttft_ms:+.0f} ms"),
    ]
    lefts = [0.05, 0.37, 0.69]
    for left, (title, vals, fmt, ymax, delta) in zip(lefts, panels):
        ax = fig.add_axes([left, 0.12, 0.27, 0.58])
        bars = ax.bar([0, 1], vals, width=0.56, color=[NEUTRAL, ACCENT], edgecolor=PANEL, linewidth=2)
        style(ax, ymax)
        ax.set_xticks([0, 1], labels, color=TEXT, fontsize=13)
        ax.set_title(title)
        for i, (b, v) in enumerate(zip(bars, vals)):
            txt = fmt.format(v) + ("" if i == 0 else f"\n{delta} vs SPEED")
            ax.text(b.get_x() + b.get_width() / 2, v + ymax * 0.015, txt, ha="center", va="bottom",
                    fontsize=14 if i == 0 else 13.5, fontweight="bold", color=TEXT)
    save(fig, "speed_ram_vs_ssd.png")
    return d_single, d_agg, d_ttft_ms


def chart_context():
    ratio = KV_CONTEXT_TOKENS / KV_SPEED_TOKENS
    fig = plt.figure(figsize=(16, 9))
    header(fig, f"Same memory budget, {ratio:.1f}x the KV cache: CONTEXT mode",
           "KV cache at boot, util 0.68, 256K context, fp8 KV (vLLM's own accounting).\n"
           f"With the n-gram table in RAM it eats ~{CONSUMED_SPEED_GIB - CONSUMED_CONTEXT_GIB:.0f} GiB of the budget "
           f"(weights + non-torch: {CONSUMED_SPEED_GIB} vs {CONSUMED_CONTEXT_GIB} GiB).")
    ax = fig.add_axes([0.16, 0.2, 0.72, 0.56])
    names = ["SPEED\ntable in RAM", "CONTEXT\ntable on SSD"]
    vals = [KV_SPEED_TOKENS / 1e6, KV_CONTEXT_TOKENS / 1e6]
    bars = ax.barh([1, 0], vals, height=0.5, color=[NEUTRAL, ACCENT], edgecolor=PANEL, linewidth=2)
    ax.set_xlim(0, 3.75)
    ax.grid(axis="x", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
    ax.set_yticks([1, 0], names, color=TEXT, fontsize=15)
    ax.set_xlabel("KV cache, millions of tokens", fontsize=13)
    details = [f"{KV_SPEED_TOKENS:,} tokens   {KV_SPEED_GIB} GiB   {CONC_SPEED}x full 256K contexts",
               f"{KV_CONTEXT_TOKENS:,} tokens   {KV_CONTEXT_GIB} GiB   {CONC_CONTEXT}x full 256K contexts"]
    ax.text(vals[0] + 0.04, 1, details[0], va="center", fontsize=13.5, color=TEXT, fontweight="bold")
    ax.text(0.06, 0, details[1], va="center", fontsize=13.5, color=BG, fontweight="bold")
    ax.text(vals[1] + 0.05, 0, f"{ratio:.1f}x", ha="left", va="center", fontsize=40, fontweight="bold", color=ACCENT)
    fig.text(0.16, 0.085, "3,145,728 is exactly 3 x 2^20 and may be a block-count cap rather than everything 40.4 GiB "
             "could hold (unverified).\nSPEED does not boot at util 0.62; CONTEXT does (2,575,287 tokens).",
             fontsize=11.5, color=MUTED)
    save(fig, "context_ram_vs_ssd.png")
    return ratio


def chart_mtp():
    m0 = load("bench_mtp0_len256k.json")
    m1q, m1f = load("bench_mtp1_len256k.json"), load("bench_final_mtp1_len256k.json")
    m3 = load("bench_mtp3_len64k.json")
    singles = [
        [r["decode_tok_s"] for r in m0["single_stream"]],
        [r["decode_tok_s"] for r in m1q["single_stream"] + m1f["single_stream"]],
        [r["decode_tok_s"] for r in m3["single_stream"]],
    ]
    aggs = [[m0["x4"]["aggregate_tok_s"]],
            [m1q["x4"]["aggregate_tok_s"], m1f["x4"]["aggregate_tok_s"]],
            [m3["x4"]["aggregate_tok_s"]]]
    s_med = [statistics.median(v) for v in singles]
    a_med = [statistics.median(v) for v in aggs]

    fig = plt.figure(figsize=(16, 9))
    header(fig, "MTP sweep on one DGX Spark: MTP=1 wins, the recipe's MTP=3 loses",
           "CONTEXT mode, util 0.62, 512-token outputs, thinking off.  Bar = median of runs, dots = each run.\n"
           "GB10 is bandwidth-bound: every extra draft token costs verify time, and drafts 2-3 rarely land.")
    xl = ["MTP off", "MTP=1\n(chosen)", "MTP=3\n(recipe default)"]
    colors = [NEUTRAL, ACCENT, NEUTRAL]
    for left, title, meds, runs, ymax, fmt in [
        (0.06, "Single stream, tok/s", s_med, singles, 50, "{:.1f}"),
        (0.54, "4 streams, aggregate tok/s", a_med, aggs, 120, "{:.1f}"),
    ]:
        ax = fig.add_axes([left, 0.2, 0.41, 0.5])
        bars = ax.bar([0, 1, 2], meds, width=0.56, color=colors, edgecolor=PANEL, linewidth=2)
        style(ax, ymax)
        ax.set_xticks([0, 1, 2], xl, color=TEXT, fontsize=13)
        ax.set_title(title)
        for i, (b, m, rs) in enumerate(zip(bars, meds, runs)):
            if len(rs) > 1:
                ax.scatter([i] * len(rs), rs, s=46, color=BG, edgecolor=TEXT, linewidth=1.5, zorder=3)
            pct = "" if i == 0 else f"\n{(m / meds[0] - 1) * 100:+.0f}% vs off"
            rng = f" ({min(rs):.1f}-{max(rs):.1f})" if len(rs) > 1 and min(rs) != max(rs) else ""
            ax.text(b.get_x() + b.get_width() / 2, max(rs) + ymax * 0.015, fmt.format(m) + rng + pct,
                    ha="center", va="bottom", fontsize=13, fontweight="bold", color=TEXT)
    fig.text(0.06, 0.07, "Runs: MTP off 2 single + 1 x4 · MTP=1 5 single + 2 x4 (two boots) · MTP=3 3 single + 1 x4, "
             "measured at 64K context (the others at 256K).", fontsize=11.5, color=MUTED)
    save(fig, "mtp_sweep.png")
    return s_med, a_med


if __name__ == "__main__":
    print("A/B deltas (single %, x4 %, cold TTFT ms):", chart_speed())
    print("KV ratio:", chart_context())
    print("MTP medians (single, x4):", chart_mtp())
