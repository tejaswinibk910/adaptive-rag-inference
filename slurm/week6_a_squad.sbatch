#!/bin/bash
# AI: Claude (Anthropic). See transcript note in rag_eval.py.
# Week 6A (H100, SQuAD, FP8): is the router the right direction?
#  1) Offline budget sweep: router vs random vs learned gate at 10/25/50/75% to k=5
#  2) Online, 3 repeats (seeds 0-2): k5 k3 spread15 random cascade adaptivek learned
#  3) Online budget sweep: 10% and 50% to k=5 for spread15 / random / learned
#SBATCH --job-name=rag-w6a
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=coe
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/w6a_%j.out

echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv
export HF_HOME=/scratch/$USER/hf_cache
export VLLM_WORKER_MULTIPROC_METHOD=spawn
PY=/scratch/$USER/envs/vllm/bin/python
cd "$SLURM_SUBMIT_DIR"
mkdir -p results/w6
GATE=router_features_miniwiki_cascade.csv
[ -f "$GATE" ] || { echo "missing $GATE (made by week4_router.sbatch)"; exit 1; }

echo; echo "===== 1) offline budget sweep + learned gate (SQuAD) ====="
$PY router_signals.py --dataset squad \
    --k5 results/vllm-fp8_squad_k5_r1.csv --k3 results/logprobs/vllm-fp8_squad_k3_r1.csv \
    --confirm spread15:low conf_mean:low --gate_train $GATE \
    --budgets 0.9 0.75 0.5 0.25 \
    --out results/w6/features_squad.csv --table results/w6/sweep_squad.csv

echo; echo "===== 2) online policies, 3 repeats ====="
for SEED in 0 1 2; do
  $PY rag_batch.py --mode online --dataset squad --quant fp8 --tag fp8 --seed $SEED \
      --policies k5 k3 spread15 random cascade adaptivek learned --gate_train $GATE \
      --rates 40 60 80 100 120 --n_online 1000 --outdir results/w6
done

echo; echo "===== 3) online budget sweep ====="
for F in 0.9 0.5; do
  $PY rag_batch.py --mode online --dataset squad --quant fp8 --tag fp8 --seed 0 --frac_k3 $F \
      --policies spread15 random learned --gate_train $GATE \
      --rates 40 60 80 100 120 --n_online 1000 --outdir results/w6
done
echo "Done at $(date)"
