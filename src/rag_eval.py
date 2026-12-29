# AI: Claude (Anthropic). Per CSC290/420 policy, paste the full chat
# transcript as a comment at the end of this file before submitting.
"""
RAG profiler v2: per-stage latency + quality, addressing three caveats of v1:
  1. Answer quality: --dataset miniwiki (questions with gold answers) -> EM / F1 / contains
  2. Sample size:    --n_queries 0 (default) runs ALL test queries
  3. Output length:  --fixed_gen N forces exactly N generated tokens, so latency
                     differences between k values come only from the context
Also saves the top-k retrieval similarity scores per query (for router design).

Examples:
  python rag_eval.py --dataset scifact  --k 5 --out sf_k5.csv
  python rag_eval.py --dataset miniwiki --k 3 --out mw_k3.csv
  python rag_eval.py --dataset scifact  --k 5 --fixed_gen 32 --out sf_k5_fixed.csv
"""
import argparse, csv, math, os, random, re, socket, statistics, string, time
from collections import Counter

import faiss
import numpy as np
import torch
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer


# ---------------- timing ----------------
def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def timed(fn):
    """Run fn() and return (result, elapsed milliseconds)."""
    sync()
    t = time.perf_counter()
    out = fn()
    sync()
    return out, (time.perf_counter() - t) * 1000


# ---------------- answer-quality metrics (SQuAD-style) ----------------
_PUNCT = set(string.punctuation)


def normalize(s):
    s = "".join(ch for ch in s.lower() if ch not in _PUNCT)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(pred, gold):
    return float(normalize(pred) == normalize(gold))


def f1(pred, gold):
    p, g = normalize(pred).split(), normalize(gold).split()
    if not p or not g:
        return float(p == g)
    same = sum((Counter(p) & Counter(g)).values())
    if same == 0:
        return 0.0
    prec, rec = same / len(p), same / len(g)
    return 2 * prec * rec / (prec + rec)


def contains(pred, gold):
    g = normalize(gold)
    return float(bool(g) and g in normalize(pred))


# ---------------- datasets ----------------
def pick(cols, candidates):
    for c in candidates:
        if c in cols:
            return c
    raise KeyError(f"none of {candidates} found in columns {cols}")


def load_scifact():
    """BEIR SciFact: claims + relevance labels -> retrieval recall."""
    corpus = load_dataset("BeIR/scifact", "corpus", split="corpus")
    queries = load_dataset("BeIR/scifact", "queries", split="queries")
    qrels = load_dataset("BeIR/scifact-qrels", split="test")
    doc_ids = [str(x) for x in corpus["_id"]]
    docs = [f"{t} {x}".strip() for t, x in zip(corpus["title"], corpus["text"])]
    qtext = {str(k): v for k, v in zip(queries["_id"], queries["text"])}
    rel = {}
    for r in qrels:
        if r["score"] > 0:
            rel.setdefault(str(r["query-id"]), set()).add(str(r["corpus-id"]))
    items = [dict(qid=q, query=qtext[q], relevant=rel[q], answer=None)
             for q in rel if q in qtext]
    return doc_ids, docs, items


def load_miniwiki():
    """rag-mini-wikipedia (CC BY 3.0): questions + gold answers -> answer quality."""
    corpus = load_dataset("rag-datasets/rag-mini-wikipedia", "text-corpus", split="passages")
    qa = load_dataset("rag-datasets/rag-mini-wikipedia", "question-answer", split="test")
    tcol = pick(corpus.column_names, ["passage", "text", "content"])
    qcol = pick(qa.column_names, ["question", "query"])
    acol = pick(qa.column_names, ["answer", "answers"])
    docs = [str(x) for x in corpus[tcol]]
    doc_ids = [str(i) for i in range(len(docs))]
    items = []
    for i, r in enumerate(qa):
        ans = r[acol]
        if isinstance(ans, list):
            ans = ans[0] if ans else ""
        ans = "" if ans is None else str(ans).strip()
        if not ans or ans.lower() in {"none", "nan", "null"}:
            continue
        items.append(dict(qid=str(i), query=str(r[qcol]), relevant=None, answer=ans))
    return doc_ids, docs, items


def load_squad():
    """SQuAD v1.1 dev set (CC BY-SA 4.0): ~10.5k questions over ~2k unique
    paragraphs. Corpus = the unique paragraphs; each question's gold paragraph
    gives retrieval recall, and its (up to 3) gold answers give EM/F1 (max over
    golds, as in the official SQuAD script). Questions are shuffled with a fixed
    seed so that --n_queries takes a random sample, not the first few articles."""
    ds = load_dataset("rajpurkar/squad", split="validation")
    docs = list(dict.fromkeys(ds["context"]))          # unique, order kept
    cid = {c: i for i, c in enumerate(docs)}
    doc_ids = [str(i) for i in range(len(docs))]
    items = [dict(qid=str(q), query=str(t), relevant={str(cid[c])},
                  answer=[str(x) for x in a["text"]])
             for q, t, c, a in zip(ds["id"], ds["question"], ds["context"], ds["answers"])]
    random.Random(0).shuffle(items)
    return doc_ids, docs, items


def load_hotpot():
    """HotpotQA distractor dev set (CC BY-SA 4.0): ~7.4k multi-hop questions,
    each needing TWO gold paragraphs. Corpus = all unique paragraphs (title +
    text) pooled over every question's 10 context paragraphs, so retrieval is
    open over the whole pool. Gold paragraphs (from supporting_facts) give
    recall; the gold answer gives EM/F1. Shuffled with a fixed seed."""
    try:
        ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
    except Exception:
        ds = load_dataset("hotpot_qa", "distractor", split="validation")
    docs, did = [], {}
    items = []
    for r in ds:
        title2id = {}
        for t, sents in zip(r["context"]["title"], r["context"]["sentences"]):
            text = f"{t}: " + "".join(sents)
            if text not in did:
                did[text] = len(docs)
                docs.append(text)
            title2id[t] = did[text]
        gold = {str(title2id[t]) for t in set(r["supporting_facts"]["title"]) if t in title2id}
        items.append(dict(qid=str(r["id"]), query=str(r["question"]),
                          relevant=gold or None, answer=[str(r["answer"])]))
    doc_ids = [str(i) for i in range(len(docs))]
    random.Random(0).shuffle(items)
    return doc_ids, docs, items


LOADERS = {"scifact": load_scifact, "miniwiki": load_miniwiki, "squad": load_squad,
           "hotpot": load_hotpot}


def load_data(name):
    return LOADERS[name]()


def score_item(it, top, doc_ids, pred, fixed_gen=0):
    """Quality columns for one query: recall@k if relevance labels exist,
    EM / F1 / contains (max over gold answers) if gold answers exist."""
    out = {}
    if it["relevant"] is not None:
        out["recall"] = len({doc_ids[j] for j in top} & it["relevant"]) / len(it["relevant"])
    if it["answer"] is not None:
        golds = it["answer"] if isinstance(it["answer"], list) else [it["answer"]]
        if fixed_gen:  # forced output length -> answer quality not meaningful
            out.update(em=float("nan"), f1=float("nan"), contains=float("nan"))
        else:
            out.update(em=max(exact_match(pred, g) for g in golds),
                       f1=max(f1(pred, g) for g in golds),
                       contains=max(contains(pred, g) for g in golds))
        out["gold"] = " || ".join(golds)
    else:
        out["gold"] = ""
    return out


def build_messages(dataset, context, query):
    if dataset == "scifact":
        user = (f"Context:\n{context}\n\nClaim: {query}\n"
                "Is this claim supported by the context? Answer briefly.")
    else:
        user = (f"Context:\n{context}\n\nQuestion: {query}\n"
                "Answer with a short phrase only.")
    return [{"role": "system", "content": "Answer using only the provided context."},
            {"role": "user", "content": user}]


def nanmean(xs):
    xs = [x for x in xs if not (isinstance(x, float) and math.isnan(x))]
    return statistics.mean(xs) if xs else float("nan")


# ---------------- main ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(LOADERS), default="scifact")
    ap.add_argument("--n_queries", type=int, default=0, help="0 = all test queries")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--index", choices=["flat", "hnsw"], default="flat")
    ap.add_argument("--embedder", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--llm", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--max_new_tokens", type=int, default=64)
    ap.add_argument("--fixed_gen", type=int, default=0,
                    help="force exactly N generated tokens (isolates context effect)")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--out", default="results.csv")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    doc_ids, docs, items = load_data(args.dataset)
    if args.n_queries:
        items = items[: args.n_queries + args.warmup]
    print(f"device: {dev} | dataset: {args.dataset} | {len(docs)} docs | "
          f"{len(items) - args.warmup} eval queries (+{args.warmup} warmup)")

    # ---- offline: embed corpus + build index ----
    emb = SentenceTransformer(args.embedder, device=dev)
    doc_vecs, t_corpus = timed(lambda: emb.encode(
        docs, batch_size=64, normalize_embeddings=True,
        convert_to_numpy=True).astype(np.float32))
    d = doc_vecs.shape[1]
    index = (faiss.IndexFlatIP(d) if args.index == "flat"
             else faiss.IndexHNSWFlat(d, 32, faiss.METRIC_INNER_PRODUCT))
    _, t_build = timed(lambda: index.add(doc_vecs))
    print(f"corpus embed {t_corpus/1000:.1f}s | index build {t_build/1000:.2f}s | "
          f"vectors {doc_vecs.nbytes/1e6:.1f} MB")

    # ---- LLM ----
    tok = AutoTokenizer.from_pretrained(args.llm)
    dtype = torch.float16 if dev == "cuda" else torch.float32
    llm = AutoModelForCausalLM.from_pretrained(args.llm, dtype=dtype).to(dev).eval()
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()

    base_kw = dict(do_sample=False, pad_token_id=tok.eos_token_id)
    if args.fixed_gen:
        gen_kw = dict(max_new_tokens=args.fixed_gen, min_new_tokens=args.fixed_gen, **base_kw)
    else:
        gen_kw = dict(max_new_tokens=args.max_new_tokens, **base_kw)

    rows = []
    for i, it in enumerate(items):
        q = it["query"]
        qv, t_embed = timed(lambda: emb.encode(
            [q], normalize_embeddings=True, convert_to_numpy=True).astype(np.float32))
        (sims, idx), t_search = timed(lambda: index.search(qv, args.k))
        top = [j for j in idx[0] if j >= 0]

        context = "\n\n".join(docs[j] for j in top)
        prompt = tok.apply_chat_template(build_messages(args.dataset, context, q),
                                         tokenize=False, add_generation_prompt=True)
        inputs = tok(prompt, return_tensors="pt").to(dev)
        n_prompt = inputs["input_ids"].shape[1]

        with torch.no_grad():
            _, t_prefill = timed(lambda: llm.generate(**inputs, max_new_tokens=1, **base_kw))
            out, t_gen = timed(lambda: llm.generate(**inputs, **gen_kw))
        n_gen = out.shape[1] - n_prompt
        t_decode = max(t_gen - t_prefill, 0.0)
        pred = tok.decode(out[0, n_prompt:], skip_special_tokens=True).strip()

        if i < args.warmup:
            continue

        row = dict(qid=it["qid"], prompt_tokens=n_prompt, gen_tokens=n_gen,
                   embed_ms=t_embed, search_ms=t_search, prefill_ms=t_prefill,
                   decode_ms=t_decode, decode_ms_per_tok=t_decode / max(n_gen - 1, 1),
                   total_ms=t_embed + t_search + t_gen)
        for r in range(args.k):  # retrieval similarity scores -> router features
            row[f"score_{r+1}"] = float(sims[0][r]) if r < len(top) else float("nan")
        row["top_ids"] = ";".join(str(j) for j in top)

        row.update(score_item(it, top, doc_ids, pred, args.fixed_gen))
        row["pred"] = pred.replace("\n", " ")
        row["engine"] = "hf"
        row["host"] = socket.gethostname()
        row["job"] = os.environ.get("SLURM_JOB_ID", "")
        rows.append(row)

        if len(rows) % 50 == 0:
            print(f"  ... {len(rows)} queries done", flush=True)

    # ---- summary ----
    mean = lambda key: nanmean([r[key] for r in rows])
    total = mean("total_ms")
    mode = f"fixed_gen={args.fixed_gen}" if args.fixed_gen else f"max_new={args.max_new_tokens}"
    print(f"\n{len(rows)} queries | {args.dataset} | k={args.k} | index={args.index} | "
          f"{mode} | llm={args.llm}")
    print(f"{'stage':>10} {'mean ms':>10} {'p95 ms':>10} {'% total':>8}")
    for key in ["embed_ms", "search_ms", "prefill_ms", "decode_ms", "total_ms"]:
        xs = [r[key] for r in rows]
        print(f"{key[:-3]:>10} {statistics.mean(xs):10.1f} "
              f"{np.percentile(xs, 95):10.1f} {100 * statistics.mean(xs) / total:7.1f}%")
    tot = [r["total_ms"] for r in rows]
    print(f"total p50: {np.percentile(tot, 50):.1f} ms | p95: {np.percentile(tot, 95):.1f} ms")
    print(f"decode per token: {mean('decode_ms_per_tok'):.1f} ms")
    print(f"mean prompt tokens: {mean('prompt_tokens'):.0f} | "
          f"mean generated tokens: {mean('gen_tokens'):.0f}")
    if "recall" in rows[0]:
        print(f"recall@{args.k}: {mean('recall'):.3f}")
    if "f1" in rows[0] and not args.fixed_gen:
        print(f"EM: {mean('em'):.3f} | F1: {mean('f1'):.3f} | contains: {mean('contains'):.3f}")
    if dev == "cuda":
        print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"saved per-query results to {args.out}")


if __name__ == "__main__":
    main()
