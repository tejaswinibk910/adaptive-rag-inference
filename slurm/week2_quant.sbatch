#!/bin/bash
# AI: Claude (Anthropic). See transcript note in rag_eval.py.
# Week 2b: weight quantization. Array task 1 = FP8 (quantized at load time),
# 2 = GPTQ-Int8, 3 = AWQ-Int4 (official Qwen checkpoints). Each task runs all
# three datasets at k=5 and k=3. FP16 baselines come from week 1 / week 2a.
#SBATCH --job-name=rag-quant
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=coe
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --array=1-3
#SBATCH --output=logs/quant_%A_%a.out

echo "Job $SLURM_JOB_ID (task $SLURM_ARRAY_TASK_ID) on $(hostname) at $(date)"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv

export HF_HOME=/scratch/$USER/hf_cache
export VLLM_WORKER_MULTIPROC_METHOD=spawn
PY=/scratch/$USER/envs/vllm/bin/python
cd "$SLURM_SUBMIT_DIR"
mkdir -p results

case $SLURM_ARRAY_TASK_ID in
  1) TAG=fp8;   OPTS="--quant fp8" ;;
  2) TAG=gptq8; OPTS="--llm Qwen/Qwen2.5-7B-Instruct-GPTQ-Int8" ;;
  3) TAG=awq4;  OPTS="--llm Qwen/Qwen2.5-7B-Instruct-AWQ" ;;
esac
echo "config: $TAG ($OPTS)"

for DS in miniwiki scifact squad; do
  for K in 5 3; do
    $PY rag_vllm.py --dataset $DS --k $K $OPTS --tag $TAG \
        --out results/vllm-${TAG}_${DS}_k${K}_r1.csv
  done
done

echo "Done at $(date)"
