#!/bin/bash
# AI: Claude (Anthropic). See transcript note in rag_eval.py.
# Week 2a: SQuAD v1.1 dev (~10.5k questions) on vLLM at k=5 and k=3, then the
# confirmatory router test (spread15 and s1, direction fixed on mini-wiki).
#SBATCH --job-name=rag-squad
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=coe
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/squad_%j.out

echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv

export HF_HOME=/scratch/$USER/hf_cache
export VLLM_WORKER_MULTIPROC_METHOD=spawn
PY=/scratch/$USER/envs/vllm/bin/python
cd "$SLURM_SUBMIT_DIR"
mkdir -p results

$PY rag_vllm.py --dataset squad --k 5 --out results/vllm_squad_k5_r1.csv
$PY rag_vllm.py --dataset squad --k 3 --out results/vllm_squad_k3_r1.csv

echo; echo "==================== ROUTER (SQuAD) ===================="
$PY router_signals.py --dataset squad \
    --k5 results/vllm_squad_k5_r1.csv --k3 results/vllm_squad_k3_r1.csv \
    --confirm spread15:low s1:low \
    --out router_features_squad.csv --table router_results_squad.csv

echo "Done at $(date)"
