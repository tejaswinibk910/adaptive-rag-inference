#!/bin/bash
# AI: Claude (Anthropic). See transcript note in rag_eval.py.
# Week 6C: same SQuAD tests on an A100, which has NO native FP8 math
# (vLLM stores FP8 weights and converts them to 16-bit before multiplying).
# Check the GPU name BlueHive uses first:   sinfo -o "%P %G" | grep -i gpu
# and edit --gres / --partition below to match.
#SBATCH --job-name=rag-w6c
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=gpu
#SBATCH --gres=gpu:A100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/w6c_%j.out

echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv
export HF_HOME=/scratch/$USER/hf_cache
export VLLM_WORKER_MULTIPROC_METHOD=spawn
PY=/scratch/$USER/envs/vllm/bin/python
cd "$SLURM_SUBMIT_DIR"
mkdir -p results/w6
OUT=results/w6

echo "===== one query at a time: FP16 vs FP8, k=5 and k=3 ====="
$PY rag_vllm.py --dataset squad --n_queries 2000 --k 5 --tag a100 --out $OUT/vllm-a100_squad_k5_r1.csv
$PY rag_vllm.py --dataset squad --n_queries 2000 --k 5 --quant fp8 --tag fp8-a100 --out $OUT/vllm-fp8-a100_squad_k5_r1.csv
$PY rag_vllm.py --dataset squad --n_queries 2000 --k 3 --quant fp8 --tag fp8-a100 --out $OUT/vllm-fp8-a100_squad_k3_r1.csv

echo; echo "===== online policies (A100) ====="
$PY rag_batch.py --mode online --dataset squad --quant fp8 --tag fp8-a100 --seed 0 \
    --policies k5 k3 spread15 random --rates 20 30 40 50 60 80 --n_online 1000 --outdir $OUT
echo "Done at $(date)"
