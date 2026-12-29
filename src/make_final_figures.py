# AI: Claude (Anthropic). Per CSC290/420 policy, paste the full chat
# transcript as a comment at the end of this file before submitting.
"""
Week 6: final summary table + report figures, built only from result CSVs that
already exist in the project folder (no GPU needed; run on the login node).

Outputs (in --outdir, default figures/):
  final_summary.csv          batch-1 latency/quality per system and dataset
  fig1_latency_breakdown.png p50 latency: (HF) -> vLLM FP16 -> FP8 -> FP8 + router
  fig2_throughput_batch.png  throughput vs batch size (SQuAD): k=3 vs k=5, FP16 vs FP8
  fig3_online_latency.png    p50 latency vs arrival rate for the 5 routing policies
  fig4_capacity_quality.png  capacity vs F1 for the 5 routing policies
  fig5_quantization.png      decode ms/token and quality change per weight format

The FP8 + router row applies spread15 exactly like the confirmatory test: the
25% of queries with the lowest (score_1 - score_5) go to k=5, the rest to k=3.
The threshold is a quantile of the signal itself (no labels used).

Usage:
  python make_final_figures.py --results results --outdir figures
"""
import argparse, os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Colors: validated categorical palette (light mode), assigned in fixed order.
# Below 3:1 contrast for some slots, so every series also gets a marker shape
# and a legend or direct label (never color alone).
C = {"spread15": "#257de0", "k5": "#f47230", "k3": "#00b894", "random": "#f2a600",
     "cascade": "#ee7fac"}
BAR = "#257de0"
FP16_LINE = "#6a4ce2"   # violet slot: FP16 is not a routing policy, so it does not reuse the router's blue
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
MARK = {"spread15": "o", "k5": "s", "k3": "^", "random": "D", "cascade": "v"}
NAME = {"k5": "always k=5", "k3": "always k=3", "spread15": "spread15 router",
        "random": "random (control)", "cascade": "confidence cascade"}

# Weight memory read from the vLLM logs ("Model loading took X GiB")
WEIGHT_GIB = {"FP16": 14.29, "FP8": 8.17, "GPTQ-Int8": 8.33, "AWQ-Int4": 5.37}


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=10)
    ax.set_xlabel(xlabel, color=INK2)
    ax.set_ylabel(ylabel, color=INK2)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")
    ax.tick_params(colors=INK2)


def read(path):
    if not os.path.exists(path):
        print(f"  (missing, skipped) {path}")
        return None
    return pd.read_csv(path, dtype={"qid": str})


def quality_col(dataset):
    return "recall" if dataset == "scifact" else "f1"


def summarize(df, metric, lat="total_ms"):
    return dict(p50_ms=df[lat].median(), p95_ms=df[lat].quantile(0.95),
                mean_ms=df[lat].mean(), quality=df[metric].mean(), n=len(df))


def routed(k5, k3, metric, frac_k3=0.75):
    """spread15 router: lowest (1 - frac_k3) share of spread15 -> k=5."""
    a = k5.set_index("qid")
    b = k3.set_index("qid")
    common = a.index.intersection(b.index)
    a, b = a.loc[common], b.loc[common]
    spread = a["score_1"] - a["score_5"]
    use5 = spread <= spread.quantile(1 - frac_k3)
    out = pd.DataFrame({"total_ms": np.where(use5, a["total_ms"], b["total_ms"]),
                        metric: np.where(use5, a[metric], b[metric])}, index=common)
    return out, use5.mean()


def batch1_table(R):
    rows = []
    for ds in ["miniwiki", "squad"]:
        m = quality_col(ds)
        systems = [("HF FP16, k=5", f"hf_{ds}_k5_r1.csv"),
                   ("vLLM FP16, k=5", f"vllm_{ds}_k5_r1.csv"),
                   ("vLLM FP8, k=5", f"vllm-fp8_{ds}_k5_r1.csv")]
        for name, f in systems:
            df = read(os.path.join(R, f))
            if df is not None:
                rows.append(dict(dataset=ds, system=name, **summarize(df, m)))
        k5 = read(os.path.join(R, f"vllm-fp8_{ds}_k5_r1.csv"))
        k3 = read(os.path.join(R, f"vllm-fp8_{ds}_k3_r1.csv"))
        if k5 is not None and k3 is not None:
            r, share5 = routed(k5, k3, m)
            rows.append(dict(dataset=ds, system="vLLM FP8 + spread15 router", **summarize(r, m),
                             share_k5=share5))
    return pd.DataFrame(rows)


def fig1(table, out):
    dss = [d for d in ["miniwiki", "squad"] if d in set(table.dataset)]
    if not dss:
        return
    fig, axes = plt.subplots(1, len(dss), figsize=(5.2 * len(dss), 4.2), squeeze=False)
    titles = {"miniwiki": "mini-wikipedia", "squad": "SQuAD"}
    for ax, ds in zip(axes[0], dss):
        t = table[table.dataset == ds]
        labels = [s.replace("vLLM ", "").replace(", k=5", "\nk=5").replace(" + spread15 router", "\n+ router")
                  for s in t.system]
        x = np.arange(len(t))
        ax.bar(x, t.p50_ms, width=0.55, color=BAR, edgecolor="white", linewidth=2)
        for xi, (p50, q) in enumerate(zip(t.p50_ms, t.quality)):
            ax.text(xi, p50 + t.p50_ms.max() * 0.02, f"{p50:.0f} ms", ha="center", va="bottom",
                    fontsize=10, color=INK)
            ax.text(xi, t.p50_ms.max() * 0.04, f"F1 {q:.3f}", ha="center", va="bottom",
                    fontsize=9, color="white")
        ax.set_xticks(x, labels, fontsize=9)
        ax.set_ylim(0, t.p50_ms.max() * 1.15)
        style(ax, f"{titles[ds]}: median latency, batch 1", "", "p50 latency (ms)")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig2(R, out):
    B = os.path.join(R, "batch")
    series = [("FP8, k=3", "fp8_squad_k3_static.csv", "k3"),
              ("FP8, k=5", "fp8_squad_k5_static.csv", "k5"),
              ("FP16, k=5", "fp16_squad_k5_static.csv", "fp16")]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    plotted = False
    for name, f, key in series:
        df = read(os.path.join(B, f))
        if df is None:
            continue
        labels = df["batch"].astype(str).tolist()
        ax.plot(range(len(df)), df["qps"], color=C.get(key, FP16_LINE), marker=MARK.get(key, "o"), markersize=7,
                linewidth=2, label=name)
        ax.text(len(df) - 1 + 0.12, df["qps"].iloc[-1], name, va="center", fontsize=9, color=INK)
        plotted = True
    if not plotted:
        plt.close(fig)
        return
    ax.set_xticks(range(len(labels)), labels)
    ax.set_xlim(-0.3, len(labels) - 1 + 1.3)
    ax.set_ylim(0, None)
    style(ax, "SQuAD: throughput vs batch size", "batch size (static batches)", "queries / second")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig3_4(R, out3, out4):
    df = read(os.path.join(R, "batch", "fp8_squad_online_policies.csv"))
    if df is None:
        return None
    order = [p for p in ["k5", "cascade", "random", "spread15", "k3"] if p in set(df.policy)]

    fig, ax = plt.subplots(figsize=(6.6, 4.3))
    for p in order:
        d = df[df.policy == p].sort_values("rate_qps")
        ax.plot(d.rate_qps, d.p50_ms, color=C[p], marker=MARK[p], markersize=7, linewidth=2,
                label=NAME[p])
    ax.set_yscale("log")
    style(ax, "SQuAD, FP8: median latency under load", "arrival rate (queries / second)",
          "p50 latency (ms, log scale)")
    ax.grid(axis="y", which="minor", color="#f2f2f2", linewidth=0.6)
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(out3, dpi=200)
    plt.close(fig)

    cap = df.groupby("policy").agg(capacity=("achieved_qps", "max"), f1=("f1", "mean")).loc[order]
    fig, ax = plt.subplots(figsize=(6.4, 4.3))
    ax.scatter(cap.capacity, cap.f1, s=70, color=BAR, edgecolor="white", linewidth=2, zorder=3)
    offsets = {"k5": (6, 4), "k3": (6, 6), "spread15": (6, 6), "random": (-6, -16), "cascade": (-6, 6)}
    for p, r in cap.iterrows():
        dx, dy = offsets.get(p, (6, 4))
        ax.annotate(f"{NAME[p]}\n{r.capacity:.0f} q/s, F1 {r.f1:.3f}", (r.capacity, r.f1),
                    xytext=(dx, dy), textcoords="offset points", fontsize=8.5, color=INK,
                    ha="right" if dx < 0 else "left")
    ax.set_xlim(cap.capacity.min() - 8, cap.capacity.max() + 22)
    pad = (cap.f1.max() - cap.f1.min()) * 0.35
    ax.set_ylim(cap.f1.min() - pad, cap.f1.max() + pad)
    style(ax, "SQuAD, FP8: capacity vs quality", "max sustained throughput (queries / second)", "F1")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    fig.tight_layout()
    fig.savefig(out4, dpi=200)
    plt.close(fig)
    return cap


def fig5(R, out):
    rows = []
    for name, tag in [("FP16", "vllm"), ("FP8", "vllm-fp8"), ("GPTQ-Int8", "vllm-gptq8"),
                      ("AWQ-Int4", "vllm-awq4")]:
        df = read(os.path.join(R, f"{tag}_squad_k5_r1.csv"))
        if df is not None:
            rows.append(dict(config=name, ms_per_tok=df.decode_ms_per_tok.mean(), f1=df.f1.mean()))
    if len(rows) < 2:
        return None
    t = pd.DataFrame(rows)
    base_f1 = t.loc[t.config == "FP16", "f1"].iloc[0] if "FP16" in set(t.config) else np.nan
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    x = np.arange(len(t))
    ax.bar(x, t.ms_per_tok, width=0.55, color=BAR, edgecolor="white", linewidth=2)
    for xi, r in t.iterrows():
        d = r.f1 - base_f1
        ax.text(xi, r.ms_per_tok + 0.08, f"{r.ms_per_tok:.2f} ms", ha="center", va="bottom",
                fontsize=10, color=INK)
        ax.text(xi, 0.15, f"{WEIGHT_GIB.get(r.config, float('nan')):.1f} GiB\nF1 {d:+.3f}",
                ha="center", va="bottom", fontsize=8.5, color="white")
    ax.set_xticks(x, t.config)
    ax.set_ylim(0, t.ms_per_tok.max() * 1.18)
    style(ax, "SQuAD, k=5: decode time per token by weight format", "",
          "decode ms / token (batch 1)")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--outdir", default="figures")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})

    table = batch1_table(args.results)
    if len(table):
        table.to_csv(os.path.join(args.outdir, "final_summary.csv"), index=False)
        print("\n== Batch-1 summary (quality = F1) ==")
        for ds, t in table.groupby("dataset", sort=False):
            base = t[t.system == "vLLM FP16, k=5"]
            b50 = base.p50_ms.iloc[0] if len(base) else np.nan
            bq = base.quality.iloc[0] if len(base) else np.nan
            print(f"\n{ds}")
            for _, r in t.iterrows():
                extra = f" | k=5 for {100 * r.share_k5:.0f}%" if pd.notna(r.get("share_k5", np.nan)) else ""
                print(f"  {r.system:30s} p50 {r.p50_ms:6.1f} ({100 * (r.p50_ms - b50) / b50:+4.0f}% vs vLLM FP16) "
                      f"p95 {r.p95_ms:6.1f}  F1 {r.quality:.3f} ({r.quality - bq:+.3f}){extra}")
        fig1(table, os.path.join(args.outdir, "fig1_latency_breakdown.png"))

    fig2(args.results, os.path.join(args.outdir, "fig2_throughput_batch.png"))
    cap = fig3_4(args.results, os.path.join(args.outdir, "fig3_online_latency.png"),
                 os.path.join(args.outdir, "fig4_capacity_quality.png"))
    if cap is not None:
        print("\n== Online capacity (SQuAD, FP8) ==")
        k5cap = cap.loc["k5", "capacity"] if "k5" in cap.index else np.nan
        for p, r in cap.iterrows():
            print(f"  {NAME[p]:20s} {r.capacity:5.1f} q/s ({100 * (r.capacity - k5cap) / k5cap:+4.0f}% vs k=5)  F1 {r.f1:.3f}")
    q = fig5(args.results, os.path.join(args.outdir, "fig5_quantization.png"))
    if q is not None:
        print("\n== Quantization (SQuAD, k=5) ==")
        print(q.to_string(index=False))
    print(f"\nfigures written to {args.outdir}/")


if __name__ == "__main__":
    main()
