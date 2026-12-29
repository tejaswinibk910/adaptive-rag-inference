# AI: Claude (Anthropic). Per CSC290/420 policy, paste the full chat
# transcript as a comment at the end of this file before submitting.
"""
Same RAG pipeline as rag_eval.py, but generation runs on vLLM instead of
Hugging Face generate. Retrieval, prompts, metrics and CSV columns are
identical, so the two engines can be compared query by query.

Examples:
  python rag_vllm.py --dataset miniwiki --k 5 --out results/vllm_miniwiki_k5_r1.csv
  python rag_vllm.py --dataset scifact  --k 3 --out results/vllm_scifact_k3_r1.csv
  python rag_vllm.py --dataset scifact  --k 5 --eager --out results/vllm-eager_scifact_k5_r1.csv
  python rag_vllm.py --dataset squad --k 5 --quant fp8 --tag fp8 --out results/vllm-fp8_squad_k5_r1.csv
  python rag_vllm.py --dataset squad --k 5 --llm Qwen/Qwen2.5-7B-Instruct-AWQ --tag awq4 \
                     --out results/vllm-awq4_squad_k5_r1.csv

Notes:
  * Prefix caching is turned OFF. Prefill is timed as a separate 1-token
    request before the full request; with caching on, the second request
    would reuse the first one's prefill and the timing would be wrong.
  * --eager disables CUDA graphs (vLLM uses them by default). Comparing the
    two isolates how much of vLLM's gain comes from graph execution.
  * Quantization: --quant fp8 quantizes the FP16 checkpoint to FP8 at load
    time. Pre-quantized checkpoints (AWQ, GPTQ) are used by pointing --llm at
    them; vLLM detects their format from the model config.
  * vLLM pre-allocates GPU memory for its KV cache, so "peak memory" from
    torch is not meaningful here; the summary reports what vLLM reserved.
"""
import argparse, csv, os, socket, statistics, time

import faiss
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from rag_eval import LOADERS, build_messages, load_data, nanmean, score_item, timed


def confidence(o):
    """Log-probabilities of the generated tokens -> answer-confidence features."""
    lps = [step[t].logprob for step, t in zip(o.logprobs or [], o.token_ids) if t in step]
    if not lps:
        return dict(conf_mean=float("nan"), conf_min=float("nan"), conf_first=float("nan"))
    return dict(conf_mean=float(np.mean(lps)), conf_min=float(np.min(lps)), conf_first=float(lps[0]))


def wall(fn):
    """Time a synchronous vLLM call (vLLM returns only after the GPU work is done)."""
    t = time.perf_counter()
    out = fn()
    return out, (time.perf_counter() - t) * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(LOADERS), default="scifact")
    ap.add_argument("--n_queries", type=int, default=0, help="0 = all test queries")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--embedder", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--llm", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--max_new_tokens", type=int, default=64)
    ap.add_argument("--fixed_gen", type=int, default=0,
                    help="force exactly N generated tokens (isolates context effect)")
    ap.add_argument("--eager", action="store_true", help="disable CUDA graphs")
    ap.add_argument("--quant", default=None, help="vLLM quantization method, e.g. fp8")
    ap.add_argument("--tag", default="", help="label added to the engine name, e.g. fp8, awq4")
    ap.add_argument("--logprobs", action="store_true",
                    help="save answer-confidence features (conf_mean/min/first) for the cascade")
    ap.add_argument("--gpu_mem", type=float, default=0.80,
                    help="fraction of GPU memory vLLM may reserve")
    ap.add_argument("--max_model_len", type=int, default=8192)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--out", default="results.csv")
    args = ap.parse_args()

    from vllm import LLM, SamplingParams  # imported late so --help works without vLLM

    doc_ids, docs, items = load_data(args.dataset)
    if args.n_queries:
        items = items[: args.n_queries + args.warmup]
    host, job = socket.gethostname(), os.environ.get("SLURM_JOB_ID", "")
    print(f"host {host} | job {job} | dataset {args.dataset} | {len(docs)} docs | "
          f"{len(items) - args.warmup} eval queries (+{args.warmup} warmup)")

    # ---- retrieval (identical to rag_eval.py) ----
    emb = SentenceTransformer(args.embedder, device="cuda")
    doc_vecs = emb.encode(docs, batch_size=64, normalize_embeddings=True,
                          convert_to_numpy=True).astype(np.float32)
    index = faiss.IndexFlatIP(doc_vecs.shape[1])
    index.add(doc_vecs)

    # ---- vLLM engine ----
    llm = LLM(model=args.llm, dtype="float16", seed=0, quantization=args.quant,
              enable_prefix_caching=False, enforce_eager=args.eager,
              gpu_memory_utilization=args.gpu_mem, max_model_len=args.max_model_len)
    tok = llm.get_tokenizer()

    sp_prefill = SamplingParams(temperature=0.0, max_tokens=1)
    lp = 1 if args.logprobs else None
    if args.fixed_gen:
        sp_gen = SamplingParams(temperature=0.0, max_tokens=args.fixed_gen,
                                min_tokens=args.fixed_gen, ignore_eos=True, logprobs=lp)
    else:
        sp_gen = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens, logprobs=lp)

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
        n_prompt = len(tok(prompt)["input_ids"])

        _, t_prefill = wall(lambda: llm.generate([prompt], sp_prefill, use_tqdm=False))
        outs, t_gen = wall(lambda: llm.generate([prompt], sp_gen, use_tqdm=False))
        o = outs[0].outputs[0]
        n_gen = len(o.token_ids)
        t_decode = max(t_gen - t_prefill, 0.0)
        pred = o.text.strip()

        if i < args.warmup:
            continue

        row = dict(qid=it["qid"], prompt_tokens=n_prompt, gen_tokens=n_gen,
                   embed_ms=t_embed, search_ms=t_search, prefill_ms=t_prefill,
                   decode_ms=t_decode, decode_ms_per_tok=t_decode / max(n_gen - 1, 1),
                   total_ms=t_embed + t_search + t_gen)
        for r in range(args.k):
            row[f"score_{r+1}"] = float(sims[0][r]) if r < len(top) else float("nan")
        row["top_ids"] = ";".join(str(j) for j in top)
        if args.logprobs:
            row.update(confidence(o))

        row.update(score_item(it, top, doc_ids, pred, args.fixed_gen))
        row["pred"] = pred.replace("\n", " ")
        row["engine"] = "vllm" + ("-eager" if args.eager else "") + (f"-{args.tag}" if args.tag else "")
        row["model"] = args.llm
        row["host"], row["job"] = host, job
        rows.append(row)

        if len(rows) % 50 == 0:
            print(f"  ... {len(rows)} queries done", flush=True)

    # ---- summary ----
    mean = lambda key: nanmean([r[key] for r in rows])
    tot = [r["total_ms"] for r in rows]
    mode = f"fixed_gen={args.fixed_gen}" if args.fixed_gen else f"max_new={args.max_new_tokens}"
    print(f"\n{len(rows)} queries | {args.dataset} | k={args.k} | engine={rows[0]['engine']} | {mode}")
    print(f"{'stage':>10} {'mean ms':>10} {'p95 ms':>10} {'% total':>8}")
    for key in ["embed_ms", "search_ms", "prefill_ms", "decode_ms", "total_ms"]:
        xs = [r[key] for r in rows]
        print(f"{key[:-3]:>10} {statistics.mean(xs):10.1f} "
              f"{np.percentile(xs, 95):10.1f} {100 * statistics.mean(xs) / mean('total_ms'):7.1f}%")
    print(f"total p50: {np.percentile(tot, 50):.1f} ms | p95: {np.percentile(tot, 95):.1f} ms")
    print(f"decode per token: {mean('decode_ms_per_tok'):.1f} ms")
    print(f"mean prompt tokens: {mean('prompt_tokens'):.0f} | "
          f"mean generated tokens: {mean('gen_tokens'):.0f}")
    if "recall" in rows[0]:
        print(f"recall@{args.k}: {mean('recall'):.3f}")
    if "f1" in rows[0] and not args.fixed_gen:
        print(f"EM: {mean('em'):.3f} | F1: {mean('f1'):.3f} | contains: {mean('contains'):.3f}")
    total_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"vLLM reserved ~{args.gpu_mem * total_gb:.0f} of {total_gb:.0f} GB (KV cache pre-allocated)")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"saved per-query results to {args.out}")


if __name__ == "__main__":
    main()
