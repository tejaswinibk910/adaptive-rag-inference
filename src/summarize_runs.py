# AI: Claude (Anthropic). Per CSC290/420 policy, paste the full chat
# transcript as a comment at the end of this file before submitting.
"""
Week 1, part 1: summarize repeated runs (variance) and HF vs vLLM.

Reads every CSV in a folder named like  <engine>_<dataset>_k<K>_r<rep>.csv
(e.g. results/vllm_miniwiki_k5_r2.csv) and prints, per engine/dataset/k:
  * mean +- std ACROSS REPEATS of p50 latency, p95 latency, decode ms/token
  * quality (F1 or recall) and which hosts the repeats ran on
then the speedup of vLLM over HF using the per-repeat means.

Usage:
  python summarize_runs.py --dir results
"""
import argparse, glob, os, re

import pandas as pd

PAT = re.compile(r"(?P<engine>[a-z0-9\-]+)_(?P<dataset>miniwiki|scifact|squad)_k(?P<k>\d+)_r(?P<rep>\d+)\.csv$")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results")
    ap.add_argument("--out", default="runs_summary.csv")
    args = ap.parse_args()

    per_run = []
    for path in sorted(glob.glob(os.path.join(args.dir, "*.csv"))):
        mt = PAT.search(os.path.basename(path))
        if not mt:
            continue
        df = pd.read_csv(path)
        qual = "recall" if mt["dataset"] == "scifact" else "f1"
        per_run.append(dict(engine=mt["engine"], dataset=mt["dataset"], k=int(mt["k"]),
                            rep=int(mt["rep"]), n=len(df),
                            p50_ms=df["total_ms"].median(), p95_ms=df["total_ms"].quantile(0.95),
                            mean_ms=df["total_ms"].mean(),
                            ms_per_tok=df["decode_ms_per_tok"].mean(),
                            prefill_ms=df["prefill_ms"].mean(),
                            quality=df[qual].mean(), metric=qual,
                            host=df["host"].iloc[0] if "host" in df else "?"))
    if not per_run:
        print(f"no matching CSVs in {args.dir}/")
        return
    runs = pd.DataFrame(per_run)
    runs.to_csv(args.out, index=False)

    print("== Per configuration: mean +- std across repeats ==")
    print(f"{'engine':>11} {'dataset':>9} {'k':>2} {'reps':>4} {'p50 ms':>14} {'p95 ms':>14} "
          f"{'ms/token':>12} {'quality':>8}  hosts")
    g = runs.groupby(["engine", "dataset", "k"])
    for (eng, ds, k), d in g:
        f = lambda c: f"{d[c].mean():7.1f} +-{d[c].std(ddof=1) if len(d) > 1 else 0:5.1f}"
        print(f"{eng:>11} {ds:>9} {k:>2} {len(d):>4} {f('p50_ms'):>14} {f('p95_ms'):>14} "
              f"{f('ms_per_tok'):>12} {d['quality'].mean():8.3f}  {','.join(sorted(set(d['host'])))}")

    print("\n== Run-to-run spread (max/min of ms per token across repeats) ==")
    for (eng, ds, k), d in g:
        if len(d) > 1:
            print(f"{eng:>11} {ds:>9} k={k}: {d['ms_per_tok'].min():.1f} to "
                  f"{d['ms_per_tok'].max():.1f} ms/token ({d['ms_per_tok'].max() / d['ms_per_tok'].min():.2f}x)")

    print("\n== vLLM vs HF (means over repeats) ==")
    piv = runs.groupby(["dataset", "k", "engine"])[["p50_ms", "ms_per_tok", "quality"]].mean()
    for (ds, k) in sorted({(a, b) for a, b, _ in piv.index}):
        if (ds, k, "hf") not in piv.index:
            continue
        hf = piv.loc[(ds, k, "hf")]
        for eng in [e for (a, b, e) in piv.index if (a, b) == (ds, k) and e != "hf"]:
            v = piv.loc[(ds, k, eng)]
            print(f"{ds:>9} k={k} {eng:>11}: p50 {hf.p50_ms:.0f} -> {v.p50_ms:.0f} ms "
                  f"({100 * (v.p50_ms - hf.p50_ms) / hf.p50_ms:+.0f}%), "
                  f"ms/token {hf.ms_per_tok:.1f} -> {v.ms_per_tok:.1f}, "
                  f"quality {hf.quality:.3f} -> {v.quality:.3f}")
    print(f"\nsaved per-run table to {args.out}")


if __name__ == "__main__":
    main()
