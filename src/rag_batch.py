# AI: Claude (Anthropic). Per CSC290/420 policy, paste the full chat
# transcript as a comment at the end of this file before submitting.
"""
Week 3: batching characterization on vLLM (same retrieval, prompts and metrics
as rag_vllm.py).

Two modes:

  --mode static   Queries are processed in groups of B (default 1,4,16,64,256,
                  and 0 = all at once). For each group: embed + search the whole
                  group, then one llm.generate() call. Every request in a group
                  waits for the whole group, so per-request latency = group time.
                  Reports throughput (queries/s, output tokens/s), latency
                  p50/p95, and F1 (to check batching does not change answers).

  --mode online   Requests arrive at random times (Poisson process) at a fixed
                  rate, and vLLM's async engine batches them continuously, as a
                  real server would. Reports per-request latency p50/p95 and
                  time to first token (TTFT) at each arrival rate. Retrieval is
                  done up front here; add the measured per-query retrieval time
                  (printed at the start) for end-to-end latency.

  --policies      (online mode) compare routing policies under the same load
                  in one engine: k5, k3, spread15 (router: lowest spread15 ->
                  k=5), random (same share to k=5, at random), cascade (k=3
                  first, re-run with k=5 if mean token log-prob is low).
                  Thresholds come from a separate calibration set of queries
                  (no labels used), sized so --frac_k3 of queries stay on k=3.
                  Each request's answer is scored, so quality is reported too.
                  Week 6 adds:
                    adaptivek  Adaptive-k (Taguchi et al., EMNLP 2025): keep the
                               passages before the largest gap in the sorted
                               top-10 similarity scores (k = 1..10, no tuning)
                    learned    learned gate (in the spirit of Adaptive-RAG):
                               logistic regression on the 8 router signals,
                               trained on another dataset (--gate_train), same
                               budget as spread15 via a calibration quantile
                  --seed changes the Poisson arrival times (repeats), --frac_k3
                  the budget (sweep).

Examples:
  python rag_batch.py --mode static --dataset squad --k 5 --quant fp8 --tag fp8
  python rag_batch.py --mode online --dataset squad --k 5 --quant fp8 --tag fp8 \\
                      --rates 2 5 10 20 50 100
  python rag_batch.py --mode online --dataset squad --quant fp8 --tag fp8 \\
                      --policies k5 k3 spread15 random cascade --rates 20 40 60 80
"""
import argparse, asyncio, os, socket, time

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from rag_eval import LOADERS, build_messages, load_data, score_item


def retrieve(emb, index, docs, queries, k, batch_size):
    qv = emb.encode(queries, batch_size=batch_size, normalize_embeddings=True,
                    convert_to_numpy=True).astype(np.float32)
    sims, idx = index.search(qv, k)
    return sims, idx


def gpu_name():
    try:
        import torch
        return torch.cuda.get_device_name(0)
    except Exception:
        return ""


def adaptive_k(sims, kmax=10, kmin=1):
    """Adaptive-k: k = number of passages before the largest gap between
    consecutive sorted similarity scores (searched over the top kmax)."""
    s = sims[:, :kmax]
    gaps = s[:, :-1] - s[:, 1:]                   # gaps[:, i] = score_{i+1} - score_{i+2}
    return np.clip(np.argmax(gaps, axis=1) + 1, kmin, kmax).astype(int)


def make_prompts(tok, dataset, docs, items, idx):
    prompts = []
    for it, row in zip(items, idx):
        context = "\n\n".join(docs[j] for j in row if j >= 0)
        prompts.append(tok.apply_chat_template(build_messages(dataset, context, it["query"]),
                                               tokenize=False, add_generation_prompt=True))
    return prompts


def run_static(args, emb, index, docs, doc_ids, items):
    from vllm import LLM, SamplingParams
    llm = LLM(model=args.llm, dtype="float16", seed=0, quantization=args.quant,
              enable_prefix_caching=False, gpu_memory_utilization=args.gpu_mem,
              max_model_len=args.max_model_len)
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens)

    # warm-up (CUDA graphs, allocator) so the first batch size is not penalized
    _, widx = retrieve(emb, index, docs, [it["query"] for it in items[:8]], args.k, 8)
    llm.generate(make_prompts(tok, args.dataset, docs, items[:8], widx), sp, use_tqdm=False)

    summary, per_req = [], []
    for B in args.batch_sizes:
        bs = len(items) if B == 0 else B
        t_all = time.perf_counter()
        lat, ret_ms, gen_ms, out_tok, in_tok = [], 0.0, 0.0, 0, 0
        for start in range(0, len(items), bs):
            chunk = items[start:start + bs]
            t0 = time.perf_counter()
            sims, idx = retrieve(emb, index, docs, [it["query"] for it in chunk], args.k, len(chunk))
            prompts = make_prompts(tok, args.dataset, docs, chunk, idx)
            t1 = time.perf_counter()
            outs = llm.generate(prompts, sp, use_tqdm=False)
            t2 = time.perf_counter()
            ret_ms += (t1 - t0) * 1000
            gen_ms += (t2 - t1) * 1000
            group_ms = (t2 - t0) * 1000
            for it, row, o in zip(chunk, idx, outs):
                n_out = len(o.outputs[0].token_ids)
                out_tok += n_out
                in_tok += len(o.prompt_token_ids)
                top = [j for j in row if j >= 0]
                r = dict(batch=B, qid=it["qid"], latency_ms=group_ms, gen_tokens=n_out)
                r.update(score_item(it, top, doc_ids, o.outputs[0].text.strip()))
                lat.append(group_ms)
                per_req.append(r)
        wall = time.perf_counter() - t_all
        q = [r for r in per_req if r["batch"] == B]
        f1 = np.nanmean([r.get("f1", np.nan) for r in q])
        row = dict(engine=args.tag or "fp16", dataset=args.dataset, k=args.k,
                   batch=("all" if B == 0 else B), n=len(items), wall_s=wall,
                   qps=len(items) / wall, out_tok_per_s=out_tok / wall,
                   p50_ms=np.percentile(lat, 50), p95_ms=np.percentile(lat, 95),
                   retrieval_share=ret_ms / (ret_ms + gen_ms),
                   mean_prompt_tokens=in_tok / len(items), mean_gen_tokens=out_tok / len(items),
                   f1=f1, host=socket.gethostname())
        summary.append(row)
        print(f"B={row['batch']:>4} | {row['qps']:7.1f} q/s | {row['out_tok_per_s']:8.0f} tok/s | "
              f"p50 {row['p50_ms']:8.1f} ms | p95 {row['p95_ms']:8.1f} ms | "
              f"retrieval {100 * row['retrieval_share']:4.1f}% | F1 {f1:.3f}", flush=True)
    return pd.DataFrame(summary), pd.DataFrame(per_req)


async def run_online_async(args, prompts, items):
    from vllm import AsyncEngineArgs, AsyncLLMEngine, SamplingParams
    engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(
        model=args.llm, dtype="float16", seed=0, quantization=args.quant,
        enable_prefix_caching=False, gpu_memory_utilization=args.gpu_mem,
        max_model_len=args.max_model_len, disable_log_stats=True))
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens)

    async def one(rid, prompt, t_arrive, t0, rec):
        await asyncio.sleep(max(0.0, t_arrive - (time.perf_counter() - t0)))
        t_start = time.perf_counter()
        t_first, last = None, None
        async for out in engine.generate(prompt, sp, request_id=rid):
            if t_first is None:
                t_first = time.perf_counter()
            last = out
        t_end = time.perf_counter()
        rec.append(dict(rid=rid, latency_ms=(t_end - t_start) * 1000,
                        ttft_ms=(t_first - t_start) * 1000,
                        gen_tokens=len(last.outputs[0].token_ids)))

    # warm-up
    warm = []
    await asyncio.gather(*[one(f"warm{i}", prompts[i], 0.0, time.perf_counter(), warm)
                           for i in range(8)])

    rng = np.random.default_rng(0)
    summary = []
    for rate in args.rates:
        n = args.n_online
        arrivals = np.cumsum(rng.exponential(1.0 / rate, size=n))
        rec, t0 = [], time.perf_counter()
        await asyncio.gather(*[one(f"r{rate}-{i}", prompts[i % len(prompts)], arrivals[i], t0, rec)
                               for i in range(n)])
        wall = time.perf_counter() - t0
        lat = [r["latency_ms"] for r in rec]
        ttft = [r["ttft_ms"] for r in rec]
        row = dict(engine=args.tag or "fp16", dataset=args.dataset, k=args.k, rate_qps=rate,
                   n=n, achieved_qps=n / wall,
                   p50_ms=np.percentile(lat, 50), p95_ms=np.percentile(lat, 95),
                   ttft_p50_ms=np.percentile(ttft, 50), ttft_p95_ms=np.percentile(ttft, 95),
                   out_tok_per_s=sum(r["gen_tokens"] for r in rec) / wall,
                   host=socket.gethostname())
        summary.append(row)
        print(f"rate {rate:6.1f} q/s | achieved {row['achieved_qps']:6.1f} | "
              f"latency p50 {row['p50_ms']:7.1f} p95 {row['p95_ms']:7.1f} ms | "
              f"TTFT p50 {row['ttft_p50_ms']:6.1f} p95 {row['ttft_p95_ms']:6.1f} ms", flush=True)
    try:
        engine.shutdown()
    except Exception:
        pass
    return pd.DataFrame(summary)


async def run_policies_async(args, items, doc_ids, prompts, ak, idx, sims, calib, gate, gate_c):
    """Online load test of routing policies. prompts[k][j] = prompt for query j
    with its top-k passages; ak[j] = Adaptive-k's k; calib = (prompts3_c, spread_c);
    gate / gate_c = learned-gate scores for the queries / calibration queries."""
    prompts3, prompts5 = prompts[3], prompts[5]
    from vllm import AsyncEngineArgs, AsyncLLMEngine, SamplingParams
    engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(
        model=args.llm, dtype="float16", seed=0, quantization=args.quant,
        enable_prefix_caching=False, gpu_memory_utilization=args.gpu_mem,
        max_model_len=args.max_model_len, disable_log_stats=True))
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens)
    sp_lp = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens, logprobs=1)

    async def gen(prompt, params, rid):
        t_first, last = None, None
        async for out in engine.generate(prompt, params, request_id=rid):
            if t_first is None:
                t_first = time.perf_counter()
            last = out
        return last, t_first

    def mean_lp(out):
        o = out.outputs[0]
        lps = [st[t].logprob for st, t in zip(o.logprobs or [], o.token_ids) if t in st]
        return float(np.mean(lps)) if lps else float("-inf")

    # ---- calibration (separate queries, no labels) ----
    p3_c, spread_c = calib
    frac_k5 = 1 - args.frac_k3
    spread_thr = np.quantile(spread_c, frac_k5)          # lowest spread -> k=5
    outs = await asyncio.gather(*[gen(p, sp_lp, f"cal{i}") for i, p in enumerate(p3_c)])
    conf_c = np.array([mean_lp(o) for o, _ in outs])
    conf_thr = np.quantile(conf_c, frac_k5)               # lowest confidence -> fall back
    gate_thr = np.quantile(gate_c, 1 - frac_k5) if gate_c is not None else None  # highest -> k=5
    print(f"calibration on {len(p3_c)} queries: spread15 threshold {spread_thr:.4f}, "
          f"cascade conf threshold {conf_thr:.4f} (target {frac_k5:.0%} to k=5)", flush=True)
    if ak is not None:
        print(f"adaptive-k: mean k {np.mean(ak):.2f}, k distribution "
              f"{np.bincount(ak, minlength=11)[1:].tolist()} (k=1..10)", flush=True)

    spread = sims[:, 0] - sims[:, 4]
    rng_policy = np.random.default_rng(1 + args.seed)
    random_k5 = rng_policy.random(len(items)) < frac_k5

    async def one(policy, rate, i, t_arrive, t0, rec):
        j = i % len(items)
        await asyncio.sleep(max(0.0, t_arrive - (time.perf_counter() - t0)))
        t_start = time.perf_counter()
        rid = f"{policy}-{rate}-{i}"
        if policy == "cascade":
            out, t_first = await gen(prompts3[j], sp_lp, rid + "a")
            used = 3
            if mean_lp(out) < conf_thr:
                out, t_first = await gen(prompts5[j], sp, rid + "b")
                used = 5
        elif policy == "adaptivek":
            used = int(ak[j])
            out, t_first = await gen(prompts[used][j], sp, rid)
        else:
            use5 = {"k5": lambda: True, "k3": lambda: False,
                    "spread15": lambda: spread[j] < spread_thr,
                    "random": lambda: bool(random_k5[j]),
                    "learned": lambda: gate[j] > gate_thr}[policy]()
            used = 5 if use5 else 3
            out, t_first = await gen(prompts5[j] if use5 else prompts3[j], sp, rid)
        t_end = time.perf_counter()
        top = [x for x in idx[j][:used] if x >= 0]
        r = dict(policy=policy, rate=rate, qid=items[j]["qid"], used_k=used,
                 latency_ms=(t_end - t_start) * 1000, ttft_ms=(t_first - t_start) * 1000,
                 gen_tokens=len(out.outputs[0].token_ids))
        r.update(score_item(items[j], top, doc_ids, out.outputs[0].text.strip()))
        rec.append(r)

    warm = []
    await asyncio.gather(*[one("k3", 0, i, 0.0, time.perf_counter(), warm) for i in range(8)])

    summary, per_req = [], []
    for policy in args.policies:
        for rate in args.rates:
            arrivals = np.cumsum(np.random.default_rng(args.seed).exponential(1.0 / rate, size=args.n_online))
            rec, t0 = [], time.perf_counter()
            await asyncio.gather(*[one(policy, rate, i, arrivals[i], t0, rec)
                                   for i in range(args.n_online)])
            wall = time.perf_counter() - t0
            lat = [r["latency_ms"] for r in rec]
            row = dict(engine=args.tag or "fp16", dataset=args.dataset, policy=policy,
                       frac_k3_target=args.frac_k3, seed=args.seed, gpu=gpu_name(),
                       rate_qps=rate, n=len(rec), achieved_qps=len(rec) / wall,
                       p50_ms=np.percentile(lat, 50), p95_ms=np.percentile(lat, 95),
                       ttft_p50_ms=np.percentile([r["ttft_ms"] for r in rec], 50),
                       frac_k5=np.mean([r["used_k"] == 5 for r in rec]),
                       mean_k=np.mean([r["used_k"] for r in rec]),
                       f1=np.nanmean([r.get("f1", np.nan) for r in rec]),
                       host=socket.gethostname())
            summary.append(row)
            per_req += rec
            print(f"{policy:>9} | rate {rate:5.1f} | achieved {row['achieved_qps']:5.1f} q/s | "
                  f"p50 {row['p50_ms']:7.1f} p95 {row['p95_ms']:7.1f} ms | "
                  f"k=5 for {100 * row['frac_k5']:4.1f}% (mean k {row['mean_k']:.2f}) | "
                  f"F1 {row['f1']:.3f}", flush=True)
    try:
        engine.shutdown()
    except Exception:
        pass
    return pd.DataFrame(summary), pd.DataFrame(per_req)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["static", "online"], default="static")
    ap.add_argument("--dataset", choices=list(LOADERS), default="squad")
    ap.add_argument("--n_queries", type=int, default=2048)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--embedder", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--llm", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--quant", default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--max_new_tokens", type=int, default=64)
    ap.add_argument("--batch_sizes", type=int, nargs="+", default=[1, 4, 16, 64, 256, 0],
                    help="0 = all queries in one call")
    ap.add_argument("--rates", type=float, nargs="+", default=[2, 5, 10, 20, 50, 100])
    ap.add_argument("--n_online", type=int, default=400, help="requests per arrival rate")
    ap.add_argument("--policies", nargs="*", default=None,
                    choices=["k5", "k3", "spread15", "random", "cascade", "adaptivek", "learned"],
                    help="online mode: compare routing policies (uses k=5 retrieval for all)")
    ap.add_argument("--frac_k3", type=float, default=0.75, help="target share of queries kept on k=3")
    ap.add_argument("--n_calib", type=int, default=512, help="calibration queries (not evaluated)")
    ap.add_argument("--seed", type=int, default=0, help="arrival-time seed (repeats)")
    ap.add_argument("--gate_train", default="router_features_miniwiki_cascade.csv",
                    help="per-query features + F1 CSV (from router_signals.py) to train "
                         "the learned gate on")
    ap.add_argument("--ak_max", type=int, default=10, help="Adaptive-k: search the top N scores")
    ap.add_argument("--ak_min", type=int, default=1, help="Adaptive-k: minimum k")
    ap.add_argument("--gpu_mem", type=float, default=0.80)
    ap.add_argument("--max_model_len", type=int, default=8192)
    ap.add_argument("--outdir", default="results/batch")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    name = f"{args.tag or 'fp16'}_{args.dataset}_k{args.k}_{args.mode}"

    doc_ids, docs, items = load_data(args.dataset)
    calib_items = items[args.n_queries: args.n_queries + args.n_calib]
    items = items[: args.n_queries]
    if args.policies:
        args.k = 5
        name = (f"{args.tag or 'fp16'}_{args.dataset}_online_policies"
                f"_f{round(100 * args.frac_k3)}_s{args.seed}")
    print(f"host {socket.gethostname()} | {args.mode} | {args.dataset} | k={args.k} | "
          f"{len(items)} queries | engine {args.tag or 'fp16'}")

    emb = SentenceTransformer(args.embedder, device="cuda")
    dv = emb.encode(docs, batch_size=64, normalize_embeddings=True,
                    convert_to_numpy=True).astype(np.float32)
    index = faiss.IndexFlatIP(dv.shape[1])
    index.add(dv)

    if args.mode == "online" and args.policies:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.llm)
        nret = max(5, args.ak_max)
        sims, idx = retrieve(emb, index, docs, [it["query"] for it in items], nret, 256)
        prompts = {k: make_prompts(tok, args.dataset, docs, items, idx[:, :k]) for k in (3, 5)}
        ak = None
        if "adaptivek" in args.policies:
            ak = adaptive_k(sims, args.ak_max, args.ak_min)
            for k in sorted(set(ak.tolist()) - set(prompts)):
                prompts[k] = make_prompts(tok, args.dataset, docs, items, idx[:, :k])
        sims_c, idx_c = retrieve(emb, index, docs, [it["query"] for it in calib_items], 5, 256)
        calib = (make_prompts(tok, args.dataset, docs, calib_items, idx_c[:, :3]),
                 sims_c[:, 0] - sims_c[:, 4])
        gate = gate_c = None
        if "learned" in args.policies:
            from router_signals import features_from, fit_gate
            g = fit_gate(pd.read_csv(args.gate_train))
            gate, gate_c = g(features_from(sims, idx, dv)), g(features_from(sims_c, idx_c, dv))
            print(f"learned gate trained on {args.gate_train}", flush=True)
        summ, per_req = asyncio.run(run_policies_async(args, items, doc_ids, prompts, ak,
                                                       idx, sims, calib, gate, gate_c))
        per_req.to_csv(os.path.join(args.outdir, name + "_requests.csv"), index=False)
        summ.to_csv(os.path.join(args.outdir, name + ".csv"), index=False)
        print(f"saved {os.path.join(args.outdir, name + '.csv')}")
        return

    if args.mode == "static":
        summ, per_req = run_static(args, emb, index, docs, doc_ids, items)
        per_req.to_csv(os.path.join(args.outdir, name + "_requests.csv"), index=False)
    else:
        t = time.perf_counter()
        for it in items[:64]:  # per-query retrieval cost at batch 1, for reference
            retrieve(emb, index, docs, [it["query"]], args.k, 1)
        print(f"retrieval at batch 1: {(time.perf_counter() - t) * 1000 / 64:.1f} ms/query "
              f"(not included in online latencies)")
        _, idx = retrieve(emb, index, docs, [it["query"] for it in items], args.k, 256)
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.llm)
        prompts = make_prompts(tok, args.dataset, docs, items, idx)
        summ = asyncio.run(run_online_async(args, prompts, items))
    summ.to_csv(os.path.join(args.outdir, name + ".csv"), index=False)
    print(f"saved {os.path.join(args.outdir, name + '.csv')}")


if __name__ == "__main__":
    main()
