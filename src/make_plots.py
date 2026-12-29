# AI: Claude (Anthropic). Per CSC290/420 policy, paste the full chat
# transcript as a comment at the end of this file before submitting.
"""
Figures from rag_eval.py results. Run in the folder with the CSVs:
    python make_plots.py
Writes PNG (300 dpi) + PDF for each figure into ./figures/
  fig1_stage_breakdown   - where time goes, per dataset and k
  fig2_latency_quality   - k=5, k=3, oracle, score-gap router vs random routing
  fig3_context_only      - fixed output length: effect of context size alone
  fig4_prefill_scaling   - prefill time vs prompt length (per query)
Missing CSVs are skipped.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = "figures"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
STAGES = [("embed_ms", "Embed"), ("search_ms", "Search"),
          ("prefill_ms", "Prefill"), ("decode_ms", "Decode")]
COLORS = ["#9ecae1", "#3182bd", "#fd8d3c", "#d62728"]


def load(path):
    if not os.path.exists(path):
        print(f"skip: {path} not found")
        return None
    return pd.read_csv(path, dtype={"qid": str})


def save(fig, name):
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT}/{name}.png/.pdf")


# ---------- Fig 1: stage breakdown ----------
def fig_stage_breakdown():
    runs = [("SciFact\nk=5", "sf_k5.csv"), ("SciFact\nk=3", "sf_k3.csv"),
            ("Mini-wiki\nk=5", "mw_k5.csv"), ("Mini-wiki\nk=3", "mw_k3.csv")]
    runs = [(lbl, load(p)) for lbl, p in runs]
    runs = [(lbl, df) for lbl, df in runs if df is not None]
    if not runs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    x = np.arange(len(runs))
    for ax, pct in zip(axes, [False, True]):
        bottom = np.zeros(len(runs))
        for (col, name), color in zip(STAGES, COLORS):
            vals = np.array([df[col].mean() for _, df in runs])
            if pct:
                totals = np.array([df[[c for c, _ in STAGES]].sum(axis=1).mean() for _, df in runs])
                vals = 100 * vals / totals
            ax.bar(x, vals, bottom=bottom, color=color, label=name, width=0.6)
            bottom += vals
        ax.set_xticks(x, [lbl for lbl, _ in runs])
        ax.set_ylabel("Share of latency (%)" if pct else "Mean latency per query (ms)")
        ax.set_title("Latency share by stage" if pct else "Latency by stage")
    axes[0].legend(frameon=False)
    save(fig, "fig1_stage_breakdown")


# ---------- Fig 2: latency vs quality ----------
def router_curve(m, q5, q3, t5, t3):
    gap = m["score_3_k5"] - m["score_4_k5"]
    pts = []
    for thr in [-np.inf] + list(np.quantile(gap, np.linspace(0.05, 0.95, 19))) + [np.inf]:
        use3 = gap >= thr
        pts.append((np.where(use3, t3, t5).mean(), np.where(use3, q3, q5).mean()))
    return np.array(sorted(pts))


def fig_latency_quality():
    panels = [("SciFact (retrieval recall)", "sf_k5.csv", "sf_k3.csv", "recall", "Recall"),
              ("Mini-wiki (answer F1)", "mw_k5.csv", "mw_k3.csv", "f1", "Answer F1")]
    panels = [p for p in panels if os.path.exists(p[1]) and os.path.exists(p[2])]
    if not panels:
        print("skip: fig2 needs k5 + k3 CSVs")
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 4), squeeze=False)
    for ax, (title, f5, f3, metric, ylabel) in zip(axes[0], panels):
        a = load(f5).add_suffix("_k5").rename(columns={"qid_k5": "qid"})
        b = load(f3).add_suffix("_k3").rename(columns={"qid_k3": "qid"})
        m = a.merge(b, on="qid")
        q5, q3 = m[f"{metric}_k5"], m[f"{metric}_k3"]
        t5, t3 = m["total_ms_k5"], m["total_ms_k3"]

        # random routing = straight line between the two static configs (expected value)
        ax.plot([t3.mean(), t5.mean()], [q3.mean(), q5.mean()], "--", color="gray",
                label="Random routing (expected)")
        if "score_4_k5" in m:
            rc = router_curve(m, q5, q3, t5, t3)
            ax.plot(rc[:, 0], rc[:, 1], "o-", ms=3, color="#3182bd",
                    label="Score-gap router (sweep)")
        ok = q3 >= q5
        ax.scatter([t5.mean()], [q5.mean()], s=80, color="#d62728", zorder=3, label="Always k=5")
        ax.scatter([t3.mean()], [q3.mean()], s=80, color="#fd8d3c", zorder=3, label="Always k=3")
        ax.scatter([np.where(ok, t3, t5).mean()], [np.where(ok, q3, q5).mean()], s=140,
                   marker="*", color="#2ca02c", zorder=3, label="Oracle router")
        ax.set_xlabel("Mean end-to-end latency per query (ms)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
    axes[0][0].legend(frameon=False, fontsize=8)
    save(fig, "fig2_latency_quality")


# ---------- Fig 3: context-only effect (fixed output length) ----------
def fig_context_only():
    a, b = load("sf_k5_fixed.csv"), load("sf_k3_fixed.csv")
    if a is None or b is None:
        return
    cols = [("prefill_ms", "Prefill"), ("decode_ms", "Decode"), ("total_ms", "Total")]
    x = np.arange(len(cols))
    w = 0.38
    v5 = [a[c].mean() for c, _ in cols]
    v3 = [b[c].mean() for c, _ in cols]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(x - w / 2, v5, w, label=f"k=5 ({a['prompt_tokens'].mean():.0f} prompt tokens)",
           color="#d62728")
    ax.bar(x + w / 2, v3, w, label=f"k=3 ({b['prompt_tokens'].mean():.0f} prompt tokens)",
           color="#fd8d3c")
    for i, (p5, p3) in enumerate(zip(v5, v3)):
        ax.text(i + w / 2, p3, f"{100 * (p3 - p5) / p5:+.0f}%", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x, [n for _, n in cols])
    ax.set_ylabel("Mean latency per query (ms)")
    ax.set_title(f"Context size alone (output fixed at {int(a['gen_tokens'].mean())} tokens)")
    ax.legend(frameon=False)
    save(fig, "fig3_context_only")


# ---------- Fig 4: prefill time vs prompt length ----------
def fig_prefill_scaling():
    runs = [(p, load(p)) for p in ["sf_k5.csv", "sf_k3.csv", "mw_k5.csv", "mw_k3.csv"]]
    runs = [(p, df) for p, df in runs if df is not None]
    if not runs:
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    xs, ys = [], []
    for p, df in runs:
        ax.scatter(df["prompt_tokens"], df["prefill_ms"], s=6, alpha=0.4,
                   label=p.replace(".csv", ""))
        xs.append(df["prompt_tokens"].to_numpy())
        ys.append(df["prefill_ms"].to_numpy())
    x, y = np.concatenate(xs), np.concatenate(ys)
    slope, icpt = np.polyfit(x, y, 1)
    grid = np.linspace(x.min(), x.max(), 100)
    ax.plot(grid, slope * grid + icpt, "k--",
            label=f"fit: {slope * 1000:.1f} ms per 1k tokens + {icpt:.0f} ms")
    ax.set_xlabel("Prompt length (tokens)")
    ax.set_ylabel("Prefill time (ms)")
    ax.set_title("Prefill cost grows with retrieved context")
    ax.legend(frameon=False, fontsize=8, markerscale=3)
    save(fig, "fig4_prefill_scaling")


if __name__ == "__main__":
    fig_stage_breakdown()
    fig_latency_quality()
    fig_context_only()
    fig_prefill_scaling()
