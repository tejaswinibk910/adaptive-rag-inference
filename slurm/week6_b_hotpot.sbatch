#!/bin/bash
# AI: Claude (Anthropic). See transcript note in rag_eval.py.
# Week 6B (H100, FP8): a harder, multi-hop dataset (HotpotQA, 2 gold paragraphs
# per question). Does the router still beat random when more context matters?
#SBATCH --job-name=rag-w6b
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=coe
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/w6b_%j.out

echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv
export HF_HOME=/scratch/$USER/hf_cache
export VLLM_WORKER_MULTIPROC_METHOD=spawn
PY=/scratch/$USER/envs/vllm/bin/python
cd "$SLURM_SUBMIT_DIR"
mkdir -p results/w6
GATE=router_features_miniwiki_cascade.csv

echo "===== data check ====="
$PY -c "
from rag_eval import load_data
ids, docs, items = load_data('hotpot')
print(len(docs), 'paragraphs |', len(items), 'questions | example:', items[0])
" || exit 1

echo; echo "===== offline k=5 and k=3 (k=3 with log-probs for the cascade) ====="
$PY rag_vllm.py --dataset hotpot --n_queries 3000 --k 5 --quant fp8 --tag fp8 \
    --out results/w6/vllm-fp8_hotpot_k5_r1.csv
$PY rag_vllm.py --dataset hotpot --n_queries 3000 --k 3 --quant fp8 --tag fp8 --logprobs \
    --out results/w6/vllm-fp8_hotpot_k3_r1.csv

echo; echo "===== router test on HotpotQA (rule fixed on mini-wiki, never tuned here) ====="
$PY router_signals.py --dataset hotpot \
    --k5 results/w6/vllm-fp8_hotpot_k5_r1.csv --k3 results/w6/vllm-fp8_hotpot_k3_r1.csv \
    --confirm spread15:low conf_mean:low --gate_train $GATE \
    --budgets 0.9 0.75 0.5 0.25 \
    --out results/w6/features_hotpot.csv --table results/w6/sweep_hotpot.csv

echo; echo "===== online policies (HotpotQA) ====="
$PY rag_batch.py --mode online --dataset hotpot --quant fp8 --tag fp8 --seed 0 \
    --policies k5 k3 spread15 random cascade adaptivek learned --gate_train $GATE \
    --rates 40 60 80 100 120 --n_online 1000 --outdir results/w6
echo "Done at $(date)"
