# AI: Claude (Anthropic). Per CSC290/420 policy, paste the full chat
# transcript as a comment at the end of this file before submitting.
"""
Week 2b: quantized vLLM vs FP16 vLLM, matched query by query.

For every dataset/k it compares results/vllm-<tag>_<ds>_k<k>_r1.csv against the
FP16 baseline results/vllm_<ds>_k<k>_r1.csv and reports:
  * p50 / p95 latency and decode ms/token, with % change vs FP16
  * quality (F1, or recall for SciFact) and the paired change vs FP16 with a
    95% bootstrap confidence interval (resampling queries)
  * whether it meets the proposal target: >= 20% lower p50 latency AND
    quality loss of at most 1 point (0.01)

Usage:
  python quant_compare.py --dir results --tags fp8 gptq8 awq4
"""
import argparse, os

import numpy as np
import pandas as pd


def paired_ci(a, b, n_boot=5000, seed=0):
    """Mean of (b - a) over matched queries and its 95% bootstrap CI."""
    d = (b - a).to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    return d.mean(), np.percentile(boots, 2.5), np.percentile(boots, 97.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results")
    ap.add_argument("--tags", nargs="+", default=["fp8", "gptq8", "awq4"])
    ap.add_argument("--out", default="quant_summary.csv")
    args = ap.parse_args()

    rows = []
    print(f"{'config':>8} {'dataset':>9} {'k':>2} {'p50 ms':>15} {'p95 ms':>8} {'ms/tok':>13} "
          f"{'quality':>8} {'change vs FP16 [95% CI]':>27} {'target':>7}")
    for ds in ["miniwiki", "squad", "scifact"]:
        metric = "recall" if ds == "scifact" else "f1"
        for k in [5, 3]:
            base_path = os.path.join(args.dir, f"vllm_{ds}_k{k}_r1.csv")
            if not os.path.exists(base_path):
                continue
            base = pd.read_csv(base_path, dtype={"qid": str}).set_index("qid")
            b50, btok = base["total_ms"].median(), base["decode_ms_per_tok"].mean()
            print(f"{'fp16':>8} {ds:>9} {k:>2} {b50:8.1f}{'':>7} {base['total_ms'].quantile(.95):8.1f} "
                  f"{btok:6.2f}{'':>7} {base[metric].mean():8.3f}")
            for tag in args.tags:
                path = os.path.join(args.dir, f"vllm-{tag}_{ds}_k{k}_r1.csv")
                if not os.path.exists(path):
                    continue
                q = pd.read_csv(path, dtype={"qid": str}).set_index("qid")
                common = base.index.intersection(q.index)
                p50, tok = q["total_ms"].median(), q["decode_ms_per_tok"].mean()
                dq, lo, hi = paired_ci(base.loc[common, metric], q.loc[common, metric])
                lat_chg = 100 * (p50 - b50) / b50
                meets = (lat_chg <= -20) and (dq >= -0.01)
                print(f"{tag:>8} {ds:>9} {k:>2} {p50:8.1f} ({lat_chg:+4.0f}%) "
                      f"{q['total_ms'].quantile(.95):8.1f} {tok:6.2f} ({100 * (tok - btok) / btok:+4.0f}%) "
                      f"{q[metric].mean():8.3f} {dq:+8.3f} [{lo:+.3f}, {hi:+.3f}] "
                      f"{'yes' if meets else 'no':>7}")
                rows.append(dict(config=tag, dataset=ds, k=k, metric=metric, n=len(common),
                                 p50_ms=p50, p50_change_pct=lat_chg, ms_per_tok=tok,
                                 ms_per_tok_change_pct=100 * (tok - btok) / btok,
                                 quality=q[metric].mean(), quality_change=dq,
                                 ci_low=lo, ci_high=hi, meets_target=meets))
            print()
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print("target = p50 at least 20% below FP16 vLLM AND quality change >= -0.01")
    print("A CI that includes 0 means no detectable quality change.")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
