# AI: Claude (Anthropic). Per CSC290/420 policy, paste the full chat
# transcript as a comment at the end of this file before submitting.
"""
Week 1, part 2: offline router signals on mini-wikipedia.

Takes a k=5 run and a k=3 run (from rag_eval.py or rag_vllm.py), computes
cheap per-query signals, and tests each one as a detector of the queries
where k=5 beats k=3 (the "positives").

Signals (all free at retrieval time, no extra model):
  s4, s5, s45_mean   absolute similarity scores of passages 4 and 5
  gap34              score_3 - score_4
  spread15           score_1 - score_5
  s1                 top score (overall retrieval confidence)
  red_max, red_mean  redundancy of passages 4-5 with passages 1-3
                     (cosine similarity between passage embeddings)

Cascade signals (conf_mean, conf_min, conf_first = mean / min / first
log-probability of the k=3 answer's tokens) are added when the k=3 CSV was made
with rag_vllm.py --logprobs. Their latency is t3 + t5 on fallback, since the
cascade always generates with k=3 first.

For each signal it reports:
  * AUC for separating positives from the rest (0.5 = no signal)
  * routing results at fixed operating points (default: 75% and 90% of
    queries sent to k=3), with thresholds chosen by 5-fold cross-validation
    so they are never tuned on the queries they are tested on
  * precision / recall on the positives
  * comparison with random routing at the same budget (expected F1 and a
    p-value from 2000 random routings), and with the oracle at that budget

Confirmatory mode (--confirm): tests signals whose direction was fixed in
advance (e.g. on mini-wiki) on a NEW dataset. The threshold is just a
quantile of the signal itself (send the lowest/highest (1 - budget) share to
k=5), so it uses no labels from the new dataset: nothing is tuned on it, and
there is one test per signal per budget.

Usage:
  python router_signals.py --k5 mw_k5.csv --k3 mw_k3.csv
  python router_signals.py --dataset squad --k5 results/vllm_squad_k5_r1.csv \
      --k3 results/vllm_squad_k3_r1.csv --confirm spread15:low s1:low
  python router_signals.py --k5 results/vllm_miniwiki_k5_r1.csv \
                           --k3 results/vllm_miniwiki_k3_r1.csv --out router_features.csv
"""
import argparse

import numpy as np
import pandas as pd

SIGNALS = ["s4", "s5", "s45_mean", "gap34", "spread15", "s1", "red_max", "red_mean"]
CONF = ["conf_mean", "conf_min", "conf_first"]   # cascade signals (from a k=3 run with --logprobs)


def routed_latency(name, k5, t3, t5):
    """Retrieval-score routers pick k before generating: cost is t5 or t3.
    The cascade always runs k=3 first and re-runs k=5 on fallback: t3 (+ t5)."""
    if name.split(":")[0] in CONF:
        return t3 + np.where(k5, t5, 0.0)
    return np.where(k5, t5, t3)


def features_from(sims, idx, dv):
    """The 8 router signals from top-5 retrieval (sims, idx: n x >=5, sorted)
    and the unit-norm passage embeddings dv. Shared with rag_batch.py."""
    rows = []
    for s, ix in zip(sims, idx):
        v = dv[ix[:5]]                    # 5 x d, unit vectors
        cos = v[3:5] @ v[0:3].T           # passages 4,5 vs passages 1,2,3
        rows.append(dict(s1=s[0], s4=s[3], s5=s[4], s45_mean=(s[3] + s[4]) / 2,
                         gap34=s[2] - s[3], spread15=s[0] - s[4],
                         red_max=cos.max(), red_mean=cos.mean()))
    return pd.DataFrame(rows)


def fit_gate(train):
    """Learned gate: logistic regression on the 8 signals, label = 'k=5 beat
    k=3' (F1). Returns a function features -> P(k=5 helps)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    y = (train["f1_k5"] > train["f1_k3"]).to_numpy()
    model = make_pipeline(StandardScaler(),
                          LogisticRegression(class_weight="balanced", max_iter=2000))
    model.fit(train[SIGNALS].to_numpy(), y)
    return lambda feats: model.predict_proba(feats[SIGNALS].to_numpy())[:, 1]


def cv_gate(m, folds=5, seed=0):
    """In-dataset learned gate, 5-fold: each query is scored by a model that
    never saw it."""
    n = len(m)
    perm = np.random.default_rng(seed).permutation(n)
    out = np.zeros(n)
    for f in range(folds):
        te = perm[f::folds]
        tr = np.setdiff1d(perm, te)
        out[te] = fit_gate(m.iloc[tr])(m.iloc[te])
    return out


# ---------------- features ----------------
def compute_features(embedder, qids, dataset="miniwiki"):
    """Re-run the (deterministic) flat retrieval to get the top-5 passages and
    their embeddings. Returns a DataFrame indexed by qid."""
    import faiss
    import torch
    from sentence_transformers import SentenceTransformer
    from rag_eval import load_data

    _, docs, items = load_data(dataset)
    keep = set(qids)
    items = [it for it in items if it["qid"] in keep]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    emb = SentenceTransformer(embedder, device=dev)
    dv = emb.encode(docs, batch_size=64, normalize_embeddings=True,
                    convert_to_numpy=True).astype(np.float32)
    index = faiss.IndexFlatIP(dv.shape[1])
    index.add(dv)
    qv = emb.encode([it["query"] for it in items], batch_size=64,
                    normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
    sims, idx = index.search(qv, 5)

    f = features_from(sims, idx, dv)
    f.insert(0, "qid", [it["qid"] for it in items])
    f["r_score_1"], f["r_score_5"] = sims[:, 0], sims[:, 4]
    return f.set_index("qid")


# ---------------- evaluation ----------------
def auc(x, y):
    """P(score of a positive > score of a negative); ties count 1/2."""
    r = pd.Series(x).rank(method="average").to_numpy()
    npos, nneg = y.sum(), (~y).sum()
    if npos == 0 or nneg == 0:
        return float("nan")
    return (r[y].sum() - npos * (npos + 1) / 2) / (npos * nneg)


def cv_route(x, y, frac_k3, folds=5, seed=0):
    """Cross-validated routing decision. On each training split: pick the
    signal's direction (by AUC) and the threshold that sends the top
    (1 - frac_k3) of training queries to k=5. Apply to the held-out split."""
    n = len(x)
    perm = np.random.default_rng(seed).permutation(n)
    send_k5 = np.zeros(n, dtype=bool)
    for f in range(folds):
        te = perm[f::folds]
        tr = np.setdiff1d(perm, te)
        sign = 1.0 if auc(x[tr], y[tr]) >= 0.5 else -1.0
        z = sign * x
        thr = np.quantile(z[tr], frac_k3)
        send_k5[te] = z[te] > thr
    return send_k5


def evaluate(m, budgets, signals=SIGNALS, n_random=2000, seed=0):
    """m has columns f1_k5, f1_k3, total_ms_k5, total_ms_k3 and the signal columns."""
    q5, q3 = m["f1_k5"].to_numpy(), m["f1_k3"].to_numpy()
    t5, t3 = m["total_ms_k5"].to_numpy(), m["total_ms_k3"].to_numpy()
    y = q5 > q3
    gain = q5 - q3
    n = len(m)
    rng = np.random.default_rng(seed)

    print(f"{n} queries | k=5 better on {y.sum()} ({y.mean():.1%}) | "
          f"k=3 better on {(q3 > q5).sum()} | tie on {(q3 == q5).sum()}")
    print(f"always k=5: F1 {q5.mean():.3f}, {t5.mean():.0f} ms | "
          f"always k=3: F1 {q3.mean():.3f}, {t3.mean():.0f} ms")
    best = np.maximum(q5, q3)
    print(f"oracle (no budget): F1 {best.mean():.3f}, k=3 for {(q3 >= q5).mean():.0%}")

    print("\n== Signal quality as a detector of 'k=5 is better' ==")
    print(f"{'signal':>10} {'AUC':>6}   (AUC < 0.5 means low values point to k=5)")
    for s in signals:
        print(f"{s:>10} {auc(m[s].to_numpy(), y):6.3f}")

    out = []
    for b in budgets:
        print(f"\n== Operating point: {b:.0%} of queries to k=3 (5-fold CV thresholds) ==")
        print(f"{'router':>10} {'%k3':>5} {'F1':>6} {'ms':>6} {'prec':>5} {'rec':>5} "
              f"{'rand F1':>8} {'p':>6} {'orac F1':>8}")
        for s in signals:
            k5 = cv_route(m[s].to_numpy(), y, b, seed=seed)
            n5 = int(k5.sum())
            f1r = np.where(k5, q5, q3).mean()
            lat = routed_latency(s, k5, t3, t5).mean()
            prec = (k5 & y).sum() / max(n5, 1)
            rec = (k5 & y).sum() / max(y.sum(), 1)
            # random routing that sends the same number of queries to k=5
            rand = np.empty(n_random)
            for r in range(n_random):
                pick = np.zeros(n, dtype=bool)
                pick[rng.choice(n, n5, replace=False)] = True
                rand[r] = np.where(pick, q5, q3).mean()
            p = (rand >= f1r).mean()
            # oracle with the same budget: spend k=5 on the biggest gains
            orac = q3.copy()
            top = np.argsort(-gain)[:n5]
            orac[top] = np.maximum(q5[top], q3[top])
            print(f"{s:>10} {1 - n5 / n:5.0%} {f1r:6.3f} {lat:6.0f} {prec:5.2f} {rec:5.2f} "
                  f"{rand.mean():8.3f} {p:6.3f} {orac.mean():8.3f}")
            out.append(dict(budget=b, signal=s, frac_k3=1 - n5 / n, f1=f1r, latency_ms=lat,
                            precision=prec, recall=rec, random_f1=rand.mean(), p_value=p,
                            oracle_f1=orac.mean()))
    print("\np = fraction of random routings (same number sent to k=5) that match or beat the router."
          "\nWith so few positives, expect wide noise; p < 0.05 is the bar for 'better than random'.")
    return pd.DataFrame(out)


def confirm(m, specs, budgets, n_random=5000, seed=0):
    """Pre-registered test: signal and direction fixed in advance, threshold =
    label-free quantile of the signal on this dataset."""
    q5, q3 = m["f1_k5"].to_numpy(), m["f1_k3"].to_numpy()
    t5, t3 = m["total_ms_k5"].to_numpy(), m["total_ms_k3"].to_numpy()
    y = q5 > q3
    gain = q5 - q3
    n = len(m)
    rng = np.random.default_rng(seed)
    print("\n== CONFIRMATORY TEST (direction fixed in advance, label-free threshold) ==")
    print(f"{'signal':>14} {'%k3':>5} {'F1':>6} {'ms':>6} {'prec':>5} {'rec':>5} "
          f"{'rand F1':>8} {'p':>7} {'orac F1':>8}")
    out = []
    for spec in specs:
        name, direction = spec.split(":")
        z = -m[name].to_numpy() if direction == "low" else m[name].to_numpy()
        for b in budgets:
            n5 = int(round((1 - b) * n))
            k5 = np.zeros(n, dtype=bool)
            k5[np.argsort(-z, kind="stable")[:n5]] = True   # top (1-b) by z -> k=5
            f1r = np.where(k5, q5, q3).mean()
            lat = routed_latency(spec, k5, t3, t5).mean()
            prec = (k5 & y).sum() / max(n5, 1)
            rec = (k5 & y).sum() / max(y.sum(), 1)
            rand = np.empty(n_random)
            for r in range(n_random):
                pick = np.zeros(n, dtype=bool)
                pick[rng.choice(n, n5, replace=False)] = True
                rand[r] = np.where(pick, q5, q3).mean()
            p = (rand >= f1r).mean()
            orac = q3.copy()
            top = np.argsort(-gain)[:n5]
            orac[top] = np.maximum(q5[top], q3[top])
            print(f"{spec:>14} {1 - n5 / n:5.0%} {f1r:6.3f} {lat:6.0f} {prec:5.2f} {rec:5.2f} "
                  f"{rand.mean():8.3f} {p:7.4f} {orac.mean():8.3f}")
            out.append(dict(mode="confirm", signal=spec, budget=b, frac_k3=1 - n5 / n, f1=f1r,
                            latency_ms=lat, precision=prec, recall=rec, random_f1=rand.mean(),
                            p_value=p, oracle_f1=orac.mean()))
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k5", required=True)
    ap.add_argument("--k3", required=True)
    ap.add_argument("--dataset", default="miniwiki", choices=["miniwiki", "squad", "hotpot"])
    ap.add_argument("--confirm", nargs="*", default=[],
                    help="pre-registered signal:direction pairs, e.g. spread15:low s1:low")
    ap.add_argument("--embedder", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--budgets", type=float, nargs="+", default=[0.75, 0.90])
    ap.add_argument("--gate_train", default=None,
                    help="per-query features CSV from another dataset (e.g. "
                         "router_features_miniwiki_cascade.csv): trains a learned gate on it "
                         "and tests it here (cross-dataset); also adds a 5-fold in-dataset gate")
    ap.add_argument("--out", default="router_features.csv")
    ap.add_argument("--table", default="router_results.csv")
    args = ap.parse_args()

    a = pd.read_csv(args.k5, dtype={"qid": str}).set_index("qid")
    b = pd.read_csv(args.k3, dtype={"qid": str}).set_index("qid")
    m = pd.DataFrame({"f1_k5": a["f1"], "f1_k3": b["f1"],
                      "total_ms_k5": a["total_ms"], "total_ms_k3": b["total_ms"]}).dropna()

    conf = [c for c in CONF if c in b.columns]
    if conf:  # cascade features come from the k=3 run (generated with --logprobs)
        m = m.join(b[conf], how="inner").dropna(subset=conf)
        print(f"cascade signals found in the k=3 run: {conf}")
    feats = compute_features(args.embedder, list(m.index), args.dataset)
    m = m.join(feats, how="inner")
    if "score_1" in a:  # sanity check: recomputed retrieval matches the run
        d = (m["r_score_1"] - a.loc[m.index, "score_1"]).abs().max()
        print(f"retrieval check: max |score_1 difference| vs run = {d:.2e}")
    m.drop(columns=["r_score_1", "r_score_5"]).to_csv(args.out)
    print(f"saved per-query signals to {args.out}\n")

    specs = list(args.confirm)
    if args.gate_train:
        tr = pd.read_csv(args.gate_train, dtype={"qid": str})
        m["learned"] = fit_gate(tr)(m)          # trained on the other dataset only
        m["learned_cv"] = cv_gate(m)            # trained on 4/5 of this dataset
        specs += ["learned:high", "learned_cv:high"]
        print(f"learned gate trained on {len(tr)} queries from {args.gate_train}")
    tables = []
    if specs:
        args.confirm = specs
        tables.append(confirm(m, args.confirm, args.budgets))
        print("\n(Confirmatory rows are the real test. The exploratory table below is for context only.)\n")
    tables.append(evaluate(m, args.budgets, SIGNALS + conf).assign(mode="explore"))
    pd.concat(tables, ignore_index=True).to_csv(args.table, index=False)
    print(f"saved routing table to {args.table}")


if __name__ == "__main__":
    main()
