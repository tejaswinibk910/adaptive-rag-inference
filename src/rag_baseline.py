# AI: Claude (Anthropic). Per CSC290/420 policy, paste the full chat
# transcript as a comment at the end of this file before submitting.
"""
RAG baseline profiler: per-stage latency, memory, and retrieval recall.
Pipeline: query -> embed -> FAISS search -> prompt -> LLM (prefill + decode)

Install:
  pip install torch transformers accelerate sentence-transformers faiss-cpu datasets

Run (GPU):  python rag_baseline.py
Run (CPU):  python rag_baseline.py --llm Qwen/Qwen2.5-0.5B-Instruct --n_queries 20
Compare:    python rag_baseline.py --index hnsw
"""
import argparse, csv, statistics, time

import faiss
import numpy as np
import torch
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_queries", type=int, default=50)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--index", choices=["flat", "hnsw"], default="flat")
    ap.add_argument("--embedder", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--llm", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--max_new_tokens", type=int, default=64)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--out", default="rag_baseline.csv")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {dev}")

    # ---- data: BEIR SciFact (small: ~5k docs, labeled relevance) ----
    corpus = load_dataset("BeIR/scifact", "corpus", split="corpus")
    queries = load_dataset("BeIR/scifact", "queries", split="queries")
    qrels = load_dataset("BeIR/scifact-qrels", split="test")
    doc_ids = [str(x) for x in corpus["_id"]]
    doc_texts = [f"{t} {x}".strip() for t, x in zip(corpus["title"], corpus["text"])]
    qtext = {str(k): v for k, v in zip(queries["_id"], queries["text"])}
    rel = {}
    for r in qrels:
        if r["score"] > 0:
            rel.setdefault(str(r["query-id"]), set()).add(str(r["corpus-id"]))
    qids = [q for q in rel if q in qtext][: args.n_queries + args.warmup]

    # ---- offline: embed corpus + build index ----
    emb = SentenceTransformer(args.embedder, device=dev)
    doc_vecs, t_corpus = timed(lambda: emb.encode(
        doc_texts, batch_size=64, normalize_embeddings=True,
        convert_to_numpy=True).astype(np.float32))
    d = doc_vecs.shape[1]
    if args.index == "flat":
        index = faiss.IndexFlatIP(d)
    else:
        index = faiss.IndexHNSWFlat(d, 32, faiss.METRIC_INNER_PRODUCT)
    _, t_build = timed(lambda: index.add(doc_vecs))
    print(f"corpus: {len(doc_texts)} docs, dim {d} | embed {t_corpus/1000:.1f}s | "
          f"index build {t_build/1000:.2f}s | vectors {doc_vecs.nbytes/1e6:.1f} MB")

    # ---- LLM ----
    tok = AutoTokenizer.from_pretrained(args.llm)
    dtype = torch.float16 if dev == "cuda" else torch.float32
    llm = AutoModelForCausalLM.from_pretrained(args.llm, torch_dtype=dtype).to(dev).eval()
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # ---- online: per-query profiling ----
    rows = []
    for i, qid in enumerate(qids):
        q = qtext[qid]
        qv, t_embed = timed(lambda: emb.encode(
            [q], normalize_embeddings=True, convert_to_numpy=True).astype(np.float32))
        (_, idx), t_search = timed(lambda: index.search(qv, args.k))
        top = [j for j in idx[0] if j >= 0]
        recall = len({doc_ids[j] for j in top} & rel[qid]) / len(rel[qid])

        context = "\n\n".join(doc_texts[j] for j in top)
        msgs = [
            {"role": "system", "content": "Answer using only the provided context."},
            {"role": "user", "content": f"Context:\n{context}\n\nClaim: {q}\n"
                                        "Is this claim supported? Answer briefly."},
        ]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = tok(prompt, return_tensors="pt").to(dev)
        n_prompt = inputs["input_ids"].shape[1]

        with torch.no_grad():
            # time-to-first-token approximates prefill (processing the prompt)
            _, t_prefill = timed(lambda: llm.generate(
                **inputs, max_new_tokens=1, do_sample=False, pad_token_id=tok.eos_token_id))
            out, t_gen = timed(lambda: llm.generate(
                **inputs, max_new_tokens=args.max_new_tokens, do_sample=False,
                pad_token_id=tok.eos_token_id))
        n_gen = out.shape[1] - n_prompt
        t_decode = max(t_gen - t_prefill, 0.0)

        if i < args.warmup:  # skip warmup queries (cold caches, lazy init)
            continue
        rows.append(dict(
            qid=qid, prompt_tokens=n_prompt, gen_tokens=n_gen, recall=recall,
            embed_ms=t_embed, search_ms=t_search, prefill_ms=t_prefill,
            decode_ms=t_decode, decode_ms_per_tok=t_decode / max(n_gen - 1, 1),
            total_ms=t_embed + t_search + t_gen))

    # ---- summary ----
    mean = lambda key: statistics.mean(r[key] for r in rows)
    total = mean("total_ms")
    print(f"\n{len(rows)} queries | k={args.k} | index={args.index} | llm={args.llm}")
    print(f"{'stage':>10} {'mean ms':>10} {'p95 ms':>10} {'% total':>8}")
    for key in ["embed_ms", "search_ms", "prefill_ms", "decode_ms", "total_ms"]:
        xs = [r[key] for r in rows]
        print(f"{key[:-3]:>10} {statistics.mean(xs):10.1f} "
              f"{np.percentile(xs, 95):10.1f} {100 * statistics.mean(xs) / total:7.1f}%")
    print(f"decode per token: {mean('decode_ms_per_tok'):.1f} ms")
    print(f"mean prompt tokens: {mean('prompt_tokens'):.0f} | "
          f"mean generated tokens: {mean('gen_tokens'):.0f}")
    print(f"recall@{args.k}: {mean('recall'):.3f}")
    if dev == "cuda":
        print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"saved per-query results to {args.out}")


if __name__ == "__main__":
    main()
