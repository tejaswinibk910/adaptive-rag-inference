#!/bin/bash
# AI: Claude (Anthropic). See transcript note in rag_eval.py.
# Weeks 4-5: routing under load + confidence cascade (FP8 engine).
#  A) Offline: k=3 runs with token log-probs -> cascade signals; router analysis
#     on mini-wiki (exploratory) and SQuAD (confirmatory: conf_mean:low and
#     spread15:low, directions fixed in advance).
#  B) Online: k5 / k3 / spread15 / random / cascade under the same Poisson load.
#SBATCH --job-name=rag-router
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=coe
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/router_%j.out

echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"
export HF_HOME=/scratch/$USER/hf_cache
export VLLM_WORKER_MULTIPROC_METHOD=spawn
PY=/scratch/$USER/envs/vllm/bin/python
cd "$SLURM_SUBMIT_DIR"
mkdir -p results/logprobs

echo; echo "========== A) k=3 runs with log-probs (cascade signals) =========="
for DS in miniwiki squad; do
  $PY rag_vllm.py --dataset $DS --k 3 --quant fp8 --tag fp8 --logprobs \
      --out results/logprobs/vllm-fp8_${DS}_k3_r1.csv
done

echo; echo "========== A) router analysis: mini-wiki (exploratory) =========="
$PY router_signals.py --dataset miniwiki \
    --k5 results/vllm-fp8_miniwiki_k5_r1.csv --k3 results/logprobs/vllm-fp8_miniwiki_k3_r1.csv \
    --confirm spread15:low conf_mean:low \
    --out router_features_miniwiki_cascade.csv --table router_results_miniwiki_cascade.csv

echo; echo "========== A) router analysis: SQuAD (confirmatory) =========="
$PY router_signals.py --dataset squad \
    --k5 results/vllm-fp8_squad_k5_r1.csv --k3 results/logprobs/vllm-fp8_squad_k3_r1.csv \
    --confirm spread15:low conf_mean:low \
    --out router_features_squad_cascade.csv --table router_results_squad_cascade.csv

echo; echo "========== B) online routing policies (SQuAD, FP8) =========="
$PY rag_batch.py --mode online --dataset squad --quant fp8 --tag fp8 \
    --policies k5 k3 spread15 random cascade --rates 20 40 60 80 100 --n_online 1000

echo "Done at $(date)"
