#!/bin/bash
# AI: Claude (Anthropic). See transcript note in rag_eval.py.
#SBATCH --job-name=rag-eval
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=coe
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/eval_%j.out

echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv

export HF_HOME=/scratch/$USER/hf_cache
source activate rag
cd "$SLURM_SUBMIT_DIR"
LLM=Qwen/Qwen2.5-7B-Instruct

# Caveat 1 + 2: answer quality on QA data, all test queries
python src/rag_eval.py --dataset miniwiki --k 5 --llm $LLM --out mw_k5.csv
python src/rag_eval.py --dataset miniwiki --k 3 --llm $LLM --out mw_k3.csv

# Caveat 2: SciFact with all ~300 test queries (retrieval recall)
python src/rag_eval.py --dataset scifact --k 5 --llm $LLM --out sf_k5.csv
python src/rag_eval.py --dataset scifact --k 3 --llm $LLM --out sf_k3.csv

# Caveat 3: fixed output length -> latency change from context size alone
python src/rag_eval.py --dataset scifact --k 5 --fixed_gen 32 --llm $LLM --out sf_k5_fixed.csv
python src/rag_eval.py --dataset scifact --k 3 --fixed_gen 32 --llm $LLM --out sf_k3_fixed.csv

echo; echo "==================== ANALYSIS ===================="
echo; echo "### mini-wikipedia (answer quality, F1)"
python src/analyze.py --k5 mw_k5.csv --k3 mw_k3.csv --metric f1
echo; echo "### SciFact (retrieval recall, all queries)"
python src/analyze.py --k5 sf_k5.csv --k3 sf_k3.csv --metric recall
echo; echo "### SciFact, fixed output length (context effect only)"
python src/analyze.py --k5 sf_k5_fixed.csv --k3 sf_k3_fixed.csv --context_only

echo "Done at $(date)"
