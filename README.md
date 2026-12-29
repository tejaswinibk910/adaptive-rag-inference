# Per-Query Adaptive RAG Inference

Where does the time go in a retrieval-augmented generation (RAG) pipeline, and how much can be removed without hurting answer quality?
Final project for CSC 420 (ML Systems for Efficient AI), University of Rochester, Fall 2026.

**Pipeline:** bge-small-en-v1.5 embeddings → FAISS exact search → Qwen2.5-7B-Instruct (greedy) on vLLM.
**Hardware:** NVIDIA H100 (main), A100 (cross-GPU check), BlueHive SLURM cluster.

## Key results

| | Result |
|---|---|
| Where the time goes | Decode = **91%** of query time in the Hugging Face baseline; embedding + search < 1% |
| Serving stack | Hugging Face → vLLM + CUDA graphs + FP8: **2.7× lower median latency** (89 → 33 ms, mini-Wikipedia) |
| One query | FP8 + router vs vLLM FP16: **−31% / −36%** p50 latency, F1 within 0.8 points |
| Under load | Router raises capacity **+39%** (51 → 71 q/s) at the same F1 as always-5 (SQuAD, H100) |
| Other GPU | **+38%** capacity on A100 |
| Significance | Rule frozen on mini-Wikipedia, tested once on SQuAD: none of 5,000 random routings matched it (p < 0.0002) |
| Limit | Multi-hop HotpotQA: router no better than random |

## The router

For each query, `spread15 = s1 − s5` (top-1 minus top-5 retrieval score).
The 25% of queries with the smallest spread get 5 passages; the rest get 3.
No labels, no training, one subtraction per query.

Compared against: always-5, always-3, random routing, a confidence cascade (retry with 5 passages when mean token log-prob is low), a learned logistic-regression gate, and the largest-gap rule from Adaptive-k (Taguchi et al., 2025).

## Online load test (SQuAD, H100, FP8, mean ± sd over 3 seeds)

| Policy | Capacity (q/s) | F1 | p50 at 60 q/s |
|---|---|---|---|
| Always 5 passages | 51.2 ± 0.4 | 0.786 | 1,805 ms |
| Confidence cascade | 59.9 ± 0.2 | 0.778 | 559 ms |
| **Router (spread15)** | **71.1 ± 0.2** | **0.791** | **200 ms** |
| Random 25% to 5 | 71.2 ± 0.4 | 0.780 | 196 ms |
| Learned gate | 72.5 ± 0.2 | 0.784 | 181 ms |
| Always 3 passages | 81.8 ± 0.2 | 0.775 | 126 ms |
| Adaptive-k gap rule | 117.3 ± 4.1 | 0.761 | 65 ms |

Poisson arrivals, 1,000 requests per rate, vLLM `AsyncLLMEngine` in-process (no HTTP), prefix caching off.


## Reproduce

```bash
python -m venv env && source env/bin/activate
pip install vllm faiss-cpu sentence-transformers datasets scikit-learn pandas matplotlib
export HF_HOME=/path/to/hf_cache
# from the repo root:
sbatch slurm/week1.sbatch          # HF vs vLLM profiling
sbatch slurm/week2_quant.sbatch    # weight formats
sbatch slurm/week3_batch.sbatch    # batching
sbatch slurm/week4_router.sbatch   # router design and confirmatory test
sbatch slurm/week6_a_squad.sbatch  # online load test, all policies (also _b_hotpot, _c_a100)
```

Set `--account` and `--partition` in the `.sbatch` files for your cluster.

## Datasets

mini-Wikipedia (rag-datasets, CC BY 3.0), SQuAD v1.1 (CC BY-SA 4.0), SciFact via BEIR, HotpotQA distractor (CC BY-SA 4.0); all downloaded from the Hugging Face Hub.
