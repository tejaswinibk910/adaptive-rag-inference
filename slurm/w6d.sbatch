#!/bin/bash
#SBATCH --job-name=rag-w6d
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=coe
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#SBATCH --output=logs/w6d_%j.out
export HF_HOME=/scratch/$USER/hf_cache
PY=/scratch/$USER/envs/vllm/bin/python
cd "$SLURM_SUBMIT_DIR"
$PY train_gate.py --dataset hotpot --features results/w6/features_hotpot.csv --table results/w6/gates_hotpot.csv
$PY train_gate.py --dataset squad  --features results/w6/features_squad.csv  --table results/w6/gates_squad.csv
