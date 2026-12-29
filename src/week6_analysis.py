# AI: Claude (Anthropic). Per CSC290/420 policy, paste the full chat
# transcript as a comment at the end of this file before submitting.
"""
Week 6: summarize the week-6 runs into tables + figures (numbers only).

Reads results/w6/:
  *_online_policies_f<F>_s<S>.csv   online load tests (one row per policy x rate)
  sweep_<dataset>.csv               offline router tables (router_signals.py)
  vllm-*_squad_k*_r1.csv            one-query-at-a-time runs (A100)

Capacity of a policy = highest achieved queries/s over the tested arrival
rates (at the top rate the server is saturated, so achieved = what it can
sustain). Repeats (seeds) give mean +- std.

Usage:  python week6_analysis.py --dir results/w6
"""
import argparse, glob, os, re

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAVY, YEL, LB, GR, RED = "#001E5F", "#FFD82B", "#66A2FF", "#707070", "#C00000"
plt.rcParams.update({"font.size": 18})
PAT = re.compile(r"(?P<tag>.+)_(?P<dataset>[a-z]+)_online_policies_f(?P<f>\d+)_s(?P<seed>\d+)\.csv$")
NICE = {"k5": "Always 5", "k3": "Always 3", "spread15": "Router (spread15)", "random": "Random",
        "cascade": "Confidence cascade", "adaptivek": "Adaptive-k", "learned": "Learned gate"}


def online(d):
    rows = []
    for p in sorted(glob.glob(os.path.join(d, "*_online_policies_f*_s*.csv"))):
        m = PAT.search(os.path.basename(p))
        if not m:
            continue
        t = pd.read_csv(p)
        for pol, g in t.groupby("policy"):
            rows.append(dict(tag=m["tag"], dataset=m["dataset"], budget_k5=100 - int(m["f"]),
                             seed=int(m["seed"]), policy=pol,
                             capacity=g["achieved_qps"].max(), f1=g["f1"].mean(),
                             frac_k5=g["frac_k5"].mean(),
                             mean_k=g["mean_k"].mean() if "mean_k" in g else np.nan,
                             p50_at_60=g.loc[g["rate_qps"] == 60, "p50_ms"].mean()
                             if (g["rate_qps"] == 60).any() else np.nan))
    return pd.DataFrame(rows)


def table(o):
    agg = (o.groupby(["tag", "dataset", "budget_k5", "policy"])
            .agg(capacity=("capacity", "mean"), capacity_sd=("capacity", "std"),
                 f1=("f1", "mean"), f1_sd=("f1", "std"), mean_k=("mean_k", "mean"),
                 frac_k5=("frac_k5", "mean"), p50_at_60=("p50_at_60", "mean"),
                 repeats=("seed", "nunique"))
            .reset_index())
    base = agg[agg["policy"] == "k5"].set_index(["tag", "dataset"])["capacity"]
    agg["capacity_vs_k5_%"] = [100 * (r.capacity / base.get((r.tag, r.dataset), np.nan) - 1)
                               for r in agg.itertuples()]
    return agg


def fig_capacity(agg, tag, ds, out):
    a = agg[(agg.tag == tag) & (agg.dataset == ds) & (agg.budget_k5 == 25)]
    if a.empty:
        return
    a = a.set_index("policy").reindex([p for p in NICE if p in set(a.policy)]).reset_index()
    fig, ax = plt.subplots(figsize=(11, 5.5))
    for i, r in enumerate(a.sort_values("capacity").itertuples()):
        c = YEL if r.policy == "spread15" else NAVY
        ax.errorbar(r.capacity, r.f1, xerr=0 if np.isnan(r.capacity_sd) else r.capacity_sd,
                    yerr=0 if np.isnan(r.f1_sd) else r.f1_sd, fmt="o", ms=12, color=c,
                    mec=NAVY, mew=2, capsize=5)
        ax.annotate(f"{NICE[r.policy]}\n{r.capacity:.0f} q/s, F1 {r.f1:.3f}", (r.capacity, r.f1),
                    textcoords="offset points", xytext=(10, 8 if i % 2 == 0 else -40), fontsize=14)
    ax.set_xlabel("max sustained throughput (queries/s)")
    ax.set_ylabel("F1")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(f"{ds}, {tag}: mean ± sd over {int(a.repeats.max())} repeat(s)", fontsize=15, pad=20)
    fig.tight_layout(); fig.savefig(out, dpi=200, facecolor="white"); plt.close(fig)


def fig_sweep(d, ds, out):
    p = os.path.join(d, f"sweep_{ds}.csv")
    if not os.path.exists(p):
        return None
    t = pd.read_csv(p)
    c = t[t["mode"] == "confirm"].copy()
    c["pct_k5"] = 100 * (1 - c["frac_k3"])
    fig, ax = plt.subplots(figsize=(10, 5.5))
    sty = {"spread15:low": (YEL, "Router (spread15)"), "learned:high": (LB, "Learned gate (trained on mini-wiki)"),
           "learned_cv:high": ("#003EFF", "Learned gate (5-fold, same dataset)"),
           "conf_mean:low": (GR, "Confidence cascade")}
    for sig, (col, lab) in sty.items():
        g = c[c.signal == sig].sort_values("pct_k5")
        if len(g):
            ax.plot(g.pct_k5, g.f1, "-o", color=col, mec=NAVY, mew=1.5, lw=3, ms=10, label=lab)
    g = c[c.signal == "spread15:low"].sort_values("pct_k5")
    if len(g):
        ax.plot(g.pct_k5, g.random_f1, "--s", color=NAVY, lw=2, ms=8, label="Random (same budget)")
        ax.plot(g.pct_k5, g.oracle_f1, ":", color=RED, lw=2, label="Oracle (same budget)")
    ax.set_xlabel("% of queries sent to 5 passages"); ax.set_ylabel("F1")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=13); ax.set_title(ds, fontsize=15)
    fig.tight_layout(); fig.savefig(out, dpi=200, facecolor="white"); plt.close(fig)
    return c[["signal", "pct_k5", "f1", "latency_ms", "random_f1", "p_value", "oracle_f1"]]


def single_query(d):
    rows = []
    for p in sorted(glob.glob(os.path.join(d, "vllm-*_k*_r1.csv"))):
        t = pd.read_csv(p)
        rows.append(dict(file=os.path.basename(p), n=len(t), p50_ms=t["total_ms"].median(),
                         ms_per_tok=t["decode_ms_per_tok"].mean(),
                         f1=t["f1"].mean() if "f1" in t else np.nan,
                         recall=t["recall"].mean() if "recall" in t else np.nan,
                         host=t["host"].iloc[0] if "host" in t else ""))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/w6")
    args = ap.parse_args()
    out = os.path.join(args.dir, "summary"); os.makedirs(out, exist_ok=True)
    pd.set_option("display.width", 200); pd.set_option("display.max_columns", 20)

    o = online(args.dir)
    if len(o):
        o.to_csv(os.path.join(out, "online_per_run.csv"), index=False)
        agg = table(o)
        agg.to_csv(os.path.join(out, "online_summary.csv"), index=False)
        print("\n== ONLINE: capacity (max achieved q/s) and F1, mean over repeats ==")
        print(agg.round(3).to_string(index=False))
        for (tag, ds) in agg[["tag", "dataset"]].drop_duplicates().itertuples(index=False):
            fig_capacity(agg, tag, ds, os.path.join(out, f"capacity_{tag}_{ds}.png"))
    for ds in ["squad", "hotpot"]:
        c = fig_sweep(args.dir, ds, os.path.join(out, f"sweep_{ds}.png"))
        if c is not None:
            print(f"\n== OFFLINE BUDGET SWEEP: {ds} (rule fixed in advance; p vs random) ==")
            print(c.round(4).to_string(index=False))
    s = single_query(args.dir)
    if len(s):
        s.to_csv(os.path.join(out, "single_query.csv"), index=False)
        print("\n== ONE QUERY AT A TIME ==")
        print(s.round(3).to_string(index=False))
    print(f"\nsaved tables and figures to {out}/")


if __name__ == "__main__":
    main()
