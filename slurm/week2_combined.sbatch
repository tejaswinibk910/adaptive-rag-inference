#!/bin/bash
# AI: Claude (Anthropic). See transcript note in rag_eval.py.
# Week 2c: (1) router confirmatory test on the FP8 engine = final combined system
#          (2) SciFact latency at fixed output length (FP16 vs FP8), since
#              SciFact's p50 jumps with answer length
#SBATCH --job-name=rag-combined
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=coe
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=logs/combined_%j.out

echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"
export HF_HOME=/scratch/$USER/hf_cache
export VLLM_WORKER_MULTIPROC_METHOD=spawn
PY=/scratch/$USER/envs/vllm/bin/python
cd "$SLURM_SUBMIT_DIR"

echo; echo "==================== ROUTER on FP8: SQuAD (confirmatory) ===================="
$PY router_signals.py --dataset squad \
    --k5 results/vllm-fp8_squad_k5_r1.csv --k3 results/vllm-fp8_squad_k3_r1.csv \
    --confirm spread15:low s1:low \
    --out router_features_squad_fp8.csv --table router_results_squad_fp8.csv

echo; echo "==================== ROUTER on FP8: mini-wiki (reference) ===================="
$PY router_signals.py --dataset miniwiki \
    --k5 results/vllm-fp8_miniwiki_k5_r1.csv --k3 results/vllm-fp8_miniwiki_k3_r1.csv \
    --confirm spread15:low s1:low \
    --out router_features_miniwiki_fp8.csv --table router_results_miniwiki_fp8.csv

echo; echo "==================== SciFact fixed output length (32 tokens) ===================="
for K in 5 3; do
  $PY rag_vllm.py --dataset scifact --k $K --fixed_gen 32 \
      --out results/fixed32/vllm_scifact_k${K}_r1.csv
  $PY rag_vllm.py --dataset scifact --k $K --fixed_gen 32 --quant fp8 --tag fp8 \
      --out results/fixed32/vllm-fp8_scifact_k${K}_r1.csv
done

echo "Done at $(date)"
