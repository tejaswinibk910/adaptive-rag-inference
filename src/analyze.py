# AI: Claude (Anthropic). Per CSC290/420 policy, paste the full chat
# transcript as a comment at the end of this file before submitting.
"""
Compare k=3 vs k=5 runs from rag_eval.py.

  python analyze.py --k5 sf_k5.csv --k3 sf_k3.csv --metric recall
  python analyze.py --k5 mw_k5.csv --k3 mw_k3.csv --metric f1
  python analyze.py --k5 sf_k5_fixed.csv --k3 sf_k3_fixed.csv --context_only

Reports:
  1. Static k=5 vs k=3: latency, quality, prompt and output length
  2. Oracle router (upper bound): per query, use k=3 only if it loses no quality
  3. Realistic router: use k=3 when retrieval score gap (score_3 - score_4) is large
  4. --context_only: for fixed-output-length runs, latency change from context alone
"""
import argparse

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k5", required=True)
    ap.add_argument("--k3", required=True)
    ap.add_argument("--metric", default="recall", help="recall | f1 | em | contains")
    ap.add_argument("--context_only", action="store_true")
    args = ap.parse_args()

    a = pd.read_csv(args.k5, dtype={"qid": str})
    b = pd.read_csv(args.k3, dtype={"qid": str})
    # suffix every column explicitly (score_4/score_5 exist only in the k=5 file)
    a = a.add_suffix("_k5").rename(columns={"qid_k5": "qid"})
    b = b.add_suffix("_k3").rename(columns={"qid_k3": "qid"})
    m = a.merge(b, on="qid")
    print(f"{len(m)} queries matched")

    print("\n== Static comparison ==")
    print(f"{'':>16} {'k=5':>10} {'k=3':>10} {'change':>9}")
    for col in ["prompt_tokens", "gen_tokens", "prefill_ms", "decode_ms", "total_ms"]:
        x5, x3 = m[f"{col}_k5"].mean(), m[f"{col}_k3"].mean()
        print(f"{col:>16} {x5:10.1f} {x3:10.1f} {100 * (x3 - x5) / x5:+8.1f}%")

    if args.context_only:
        print("\nOutput length is fixed, so these differences come from context size alone.")
        return

    q5, q3 = m[f"{args.metric}_k5"], m[f"{args.metric}_k3"]
    t5, t3 = m["total_ms_k5"], m["total_ms_k3"]
    print(f"{args.metric:>16} {q5.mean():10.3f} {q3.mean():10.3f}")

    print("\n== Oracle router (upper bound: uses ground truth) ==")
    ok = q3 >= q5
    print(f"k=3 is enough for {ok.mean():.0%} of queries")
    print(f"latency {np.where(ok, t3, t5).mean():.0f} ms | "
          f"{args.metric} {np.where(ok, q3, q5).mean():.3f}")

    print("\n== Realistic router: k=3 if (score_3 - score_4) >= threshold ==")
    if "score_4_k5" not in m:
        print("score columns missing (rerun with rag_eval.py)")
        return
    gap = m["score_3_k5"] - m["score_4_k5"]
    print(f"{'threshold':>10} {'% to k=3':>9} {'latency ms':>11} {args.metric:>8}")
    thresholds = [-np.inf] + list(np.quantile(gap, [0.1, 0.25, 0.5, 0.75, 0.9])) + [np.inf]
    for thr in thresholds:
        use3 = gap >= thr
        lat = np.where(use3, t3, t5).mean()
        qual = np.where(use3, q3, q5).mean()
        label = "all k=3" if thr == -np.inf else ("all k=5" if thr == np.inf else f"{thr:.4f}")
        print(f"{label:>10} {use3.mean():8.0%} {lat:11.0f} {qual:8.3f}")
    print("\n(Routing cost is ~0: score_3 and score_4 come from the search you already ran.)")


if __name__ == "__main__":
    main()
