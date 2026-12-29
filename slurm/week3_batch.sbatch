#!/bin/bash
# AI: Claude (Anthropic). See transcript note in rag_eval.py.
# Week 3: batching characterization on SQuAD (2048 queries).
#   Static batches B = 1,4,16,64,256,all for FP8 k=5, FP8 k=3, FP16 k=5
#   Online Poisson load (2..100 q/s) for FP8 k=5 and FP8 k=3
#SBATCH --job-name=rag-batch
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=coe
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/batch_%j.out

echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"
export HF_HOME=/scratch/$USER/hf_cache
export VLLM_WORKER_MULTIPROC_METHOD=spawn
PY=/scratch/$USER/envs/vllm/bin/python
cd "$SLURM_SUBMIT_DIR"

echo; echo "========== STATIC BATCHES =========="
$PY rag_batch.py --mode static --dataset squad --k 5 --quant fp8 --tag fp8
$PY rag_batch.py --mode static --dataset squad --k 3 --quant fp8 --tag fp8
$PY rag_batch.py --mode static --dataset squad --k 5

# Online runs last: if the async engine API differs in this vLLM version,
# the static results above are already saved.
echo; echo "========== ONLINE (Poisson arrivals) =========="
$PY rag_batch.py --mode online --dataset squad --k 5 --quant fp8 --tag fp8
$PY rag_batch.py --mode online --dataset squad --k 3 --quant fp8 --tag fp8

echo "Done at $(date)"
