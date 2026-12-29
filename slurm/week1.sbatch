#!/bin/bash
# AI: Claude (Anthropic). See transcript note in rag_eval.py.
# Week 1: HF vs vLLM baseline, 3 repeated jobs (array tasks 1-3) to measure
# run-to-run variance. Each task runs both engines on both datasets, k=5 and k=3.
#SBATCH --job-name=rag-week1
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=coe
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:30:00
#SBATCH --array=1-3
#SBATCH --output=logs/week1_%A_%a.out

echo "Job $SLURM_JOB_ID (array task $SLURM_ARRAY_TASK_ID) on $(hostname) at $(date)"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv

export HF_HOME=/scratch/$USER/hf_cache
export VLLM_WORKER_MULTIPROC_METHOD=spawn
# Call the env's python directly (avoids the 'source activate' failure from last time)
PY=/scratch/$USER/envs/vllm/bin/python
cd "$SLURM_SUBMIT_DIR"
mkdir -p results
R=$SLURM_ARRAY_TASK_ID

for DS in miniwiki scifact; do
  for K in 5 3; do
    $PY rag_eval.py --dataset $DS --k $K --out results/hf_${DS}_k${K}_r${R}.csv
    $PY rag_vllm.py --dataset $DS --k $K --out results/vllm_${DS}_k${K}_r${R}.csv
  done
done

# CUDA graphs on vs off (one repeat is enough): how much of vLLM's gain is graph execution
if [ "$R" -eq 1 ]; then
  $PY rag_vllm.py --dataset scifact --k 5 --eager --out results/vllm-eager_scifact_k5_r1.csv
fi

echo "Done at $(date)"
