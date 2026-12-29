#!/bin/bash
# AI: Claude (Anthropic). See transcript note in rag_baseline.py.
#SBATCH --job-name=rag-baseline
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=coe
#SBATCH --gres=gpu:1                 # check type: sinfo -p coe -o "%P %G %N"
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/rag_%j.out

echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv

# Keep model/dataset caches on scratch, not your home quota
export HF_HOME=/scratch/$USER/hf_cache
mkdir -p "$HF_HOME"

# Activate your environment (adjust to your setup)
source activate rag

cd "$SLURM_SUBMIT_DIR"   # the folder you ran sbatch from

# Run 1: flat index baseline
python src/rag_baseline.py --llm Qwen/Qwen2.5-7B-Instruct --index flat --out flat.csv

# Run 2: HNSW for comparison
python src/rag_baseline.py --llm Qwen/Qwen2.5-7B-Instruct --index hnsw --out hnsw.csv

# Run 3: fewer retrieved chunks (k=3 vs default k=5) -> improvement potential
python src/rag_baseline.py --llm Qwen/Qwen2.5-7B-Instruct --index flat --k 3 --out flat_k3.csv

echo "Done at $(date)"
