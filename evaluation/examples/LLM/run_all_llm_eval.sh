#!/bin/bash
# LLM Evaluation Script for MMAD Benchmark
# Runs 5 models sequentially with logging

LOG_FILE="/mnt/mldata2/taejun/vlm-eval/llm_eval_log.txt"
SCRIPT_DIR="/mnt/mldata2/taejun/vlm-eval/MMAD/evaluation/examples/LLM"

# Clear log file and start fresh
echo "========================================" | tee "$LOG_FILE"
echo "LLM Evaluation Started: $(date)" | tee -a "$LOG_FILE"
echo "========================================" | tee -a "$LOG_FILE"

cd "$SCRIPT_DIR"

# 1. Qwen3-8B
echo "" | tee -a "$LOG_FILE"
echo "========================================" | tee -a "$LOG_FILE"
echo "[1/5] Qwen3-8B - Started: $(date)" | tee -a "$LOG_FILE"
echo "========================================" | tee -a "$LOG_FILE"
python qwen3_llm_query.py --model-path Qwen/Qwen3-8B 2>&1 | tee -a "$LOG_FILE"
echo "[1/5] Qwen3-8B - Finished: $(date)" | tee -a "$LOG_FILE"

# 2. DeepSeek-LLM-7B
echo "" | tee -a "$LOG_FILE"
echo "========================================" | tee -a "$LOG_FILE"
echo "[2/5] DeepSeek-LLM-7B - Started: $(date)" | tee -a "$LOG_FILE"
echo "========================================" | tee -a "$LOG_FILE"
python qwen1_5_llm_query.py --model-path deepseek-ai/deepseek-llm-7b-chat 2>&1 | tee -a "$LOG_FILE"
echo "[2/5] DeepSeek-LLM-7B - Finished: $(date)" | tee -a "$LOG_FILE"

# 3. LLaMA 3.1-8B
echo "" | tee -a "$LOG_FILE"
echo "========================================" | tee -a "$LOG_FILE"
echo "[3/5] LLaMA-3.1-8B - Started: $(date)" | tee -a "$LOG_FILE"
echo "========================================" | tee -a "$LOG_FILE"
python llama2_llm_query.py --model-path meta-llama/Llama-3.1-8B-Instruct 2>&1 | tee -a "$LOG_FILE"
echo "[3/5] LLaMA-3.1-8B - Finished: $(date)" | tee -a "$LOG_FILE"

# 4. Mixtral 8x7B
echo "" | tee -a "$LOG_FILE"
echo "========================================" | tee -a "$LOG_FILE"
echo "[4/5] Mixtral-8x7B - Started: $(date)" | tee -a "$LOG_FILE"
echo "========================================" | tee -a "$LOG_FILE"
python llama2_llm_query.py --model-path mistralai/Mixtral-8x7B-Instruct-v0.1 2>&1 | tee -a "$LOG_FILE"
echo "[4/5] Mixtral-8x7B - Finished: $(date)" | tee -a "$LOG_FILE"

# 5. Yi-1.5-9B
echo "" | tee -a "$LOG_FILE"
echo "========================================" | tee -a "$LOG_FILE"
echo "[5/5] Yi-1.5-9B - Started: $(date)" | tee -a "$LOG_FILE"
echo "========================================" | tee -a "$LOG_FILE"
python qwen1_5_llm_query.py --model-path 01-ai/Yi-1.5-9B-Chat 2>&1 | tee -a "$LOG_FILE"
echo "[5/5] Yi-1.5-9B - Finished: $(date)" | tee -a "$LOG_FILE"

echo "" | tee -a "$LOG_FILE"
echo "========================================" | tee -a "$LOG_FILE"
echo "All Evaluations Completed: $(date)" | tee -a "$LOG_FILE"
echo "========================================" | tee -a "$LOG_FILE"
