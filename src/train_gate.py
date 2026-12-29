# AI: Claude (Anthropic). Per CSC290/420 policy, paste the full chat
# transcript as a comment at the end of this file before submitting.
"""
Week 6D: train a richer gate and test it the same way as the router.

Question: is there a learnable signal that picks the queries that need 5
passages, especially on multi-hop HotpotQA where spread15 fails?

Inputs: the per-query features CSV written by router_signals.py
(F1 / latency at k=3 and k=5, the 8 retrieval signals, cascade confidence).
Adds the question embedding (same bge-small model as retrieval, so it is
free at serving time) and trains, with 5-fold cross-validation (every query
is scored by a model that never saw it):

  lr_sig       logistic regression, 8 retrieval signals   (= learned_cv)
  lr_emb       logistic regression, question embedding
  lr_emb_sig   logistic regression, embedding + signals
  ridge_gain   ridge regression on the F1 gain (k5 - k3), embedding + signals
  mlp_emb_sig  small MLP (64 hidden), embedding + signals

Label for classifiers: k=5 gave higher F1 than k=3. Each gate's score is then
routed exactly like spread15 (top X% -> k=5) at several budgets and compared
with random routing at the same budget (router_signals.confirm).

Usage:
  python train_gate.py --dataset hotpot --features results/w6/features_hotpot.csv \
      --table results/w6/gates_hotpot.csv
"""
import argparse

import numpy as np
import pandas as pd

from router_signals import SIGNALS, confirm


def embed_queries(dataset, qids, embedder):
    import torch
    from sentence_transformers import SentenceTransformer
    from rag_eval import load_data
    _, _, items = load_data(dataset)
    q = {it["qid"]: it["query"] for it in items}
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    emb = SentenceTransformer(embedder, device=dev)
    return emb.encode([q[i] for i in qids], batch_size=128, normalize_embeddings=True,
                      convert_to_numpy=True).astype(np.float32)


def models():
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    lr = lambda: make_pipeline(StandardScaler(), LogisticRegression(
        C=0.1, class_weight="balanced", max_iter=3000))
    return {
        "lr_sig": ("sig", "clf", lr),
        "lr_emb": ("emb", "clf", lr),
        "lr_emb_sig": ("emb_sig", "clf", lr),
        "ridge_gain": ("emb_sig", "reg", lambda: make_pipeline(StandardScaler(), Ridge(alpha=100.0))),
        "mlp_emb_sig": ("emb_sig", "clf", lambda: make_pipeline(StandardScaler(), MLPClassifier(
            hidden_layer_sizes=(64,), alpha=1e-2, early_stopping=True, max_iter=500,
            random_state=0))),
    }


def cv_scores(X, y_clf, y_reg, make, kind, folds=5, seed=0):
    n = len(X)
    perm = np.random.default_rng(seed).permutation(n)
    out = np.zeros(n)
    for f in range(folds):
        te = perm[f::folds]
        tr = np.setdiff1d(perm, te)
        m = make()
        if kind == "clf":
            m.fit(X[tr], y_clf[tr])
            out[te] = m.predict_proba(X[te])[:, 1]
        else:
            m.fit(X[tr], y_reg[tr])
            out[te] = m.predict(X[te])
    return out


def auc(score, y):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(y, score) if 0 < y.sum() < len(y) else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["miniwiki", "squad", "hotpot"])
    ap.add_argument("--features", required=True, help="per-query CSV from router_signals.py --out")
    ap.add_argument("--embedder", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--budgets", type=float, nargs="+", default=[0.9, 0.75, 0.5, 0.25],
                    help="fraction of queries sent to k=3")
    ap.add_argument("--table", default="gates.csv")
    args = ap.parse_args()

    m = pd.read_csv(args.features, dtype={"qid": str}).set_index("qid")
    m = m.dropna(subset=["f1_k5", "f1_k3"] + SIGNALS)
    y_clf = (m["f1_k5"] > m["f1_k3"]).to_numpy()
    y_reg = (m["f1_k5"] - m["f1_k3"]).to_numpy()
    print(f"{args.dataset}: {len(m)} queries, k=5 better on {y_clf.mean():.1%}, "
          f"worse on {(y_reg < 0).mean():.1%}, tie on {(y_reg == 0).mean():.1%}")

    E = embed_queries(args.dataset, list(m.index), args.embedder)
    S = m[SIGNALS].to_numpy()
    feats = {"sig": S, "emb": E, "emb_sig": np.hstack([E, S])}

    print("\n== 5-fold cross-validated AUC (predicting 'k=5 beats k=3') ==")
    specs = ["spread15:low"] + (["conf_mean:low"] if "conf_mean" in m else [])
    for name, (fs, kind, make) in models().items():
        m[name] = cv_scores(feats[fs], y_clf, y_reg, make, kind)
        specs.append(f"{name}:high")
        print(f"  {name:12s} AUC {auc(m[name].to_numpy(), y_clf):.3f}")
    print(f"  {'spread15':12s} AUC {auc(-m['spread15'].to_numpy(), y_clf):.3f}  (low spread -> k=5)")
    if "conf_mean" in m:
        print(f"  {'conf_mean':12s} AUC {auc(-m['conf_mean'].to_numpy(), y_clf):.3f}  (after generating)")

    t = confirm(m, specs, args.budgets)
    t.to_csv(args.table, index=False)
    print(f"\nsaved {args.table}")


if __name__ == "__main__":
    main()
