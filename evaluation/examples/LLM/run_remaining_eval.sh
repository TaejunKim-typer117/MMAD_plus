#!/bin/bash
# LLM Evaluation Script - Resume from Mistral-7B (Qwen3-8B, DeepSeek completed)

LOG_FILE="/mnt/mldata2/taejun/vlm-eval/llm_eval_log.txt"
SCRIPT_DIR="/mnt/mldata2/taejun/vlm-eval/MMAD/evaluation/examples/LLM"

echo "========================================" >> "$LOG_FILE"
echo "LLM Evaluation Resumed (tmux): $(date)" >> "$LOG_FILE"
echo "========================================" >> "$LOG_FILE"

cd "$SCRIPT_DIR"
source /mnt/mldata2/taejun/vlm-eval/mmad_env/bin/activate

# 3. Mistral-7B (replacing Mixtral-8x7B - faster alternative)
echo "" >> "$LOG_FILE"
echo "========================================" >> "$LOG_FILE"
echo "[3/4] Mistral-7B-Instruct-v0.3 - Started: $(date)" >> "$LOG_FILE"
echo "========================================" >> "$LOG_FILE"
python llama2_llm_query.py --model-path mistralai/Mistral-7B-Instruct-v0.3 2>&1 | tee -a "$LOG_FILE"
echo "[3/4] Mistral-7B-Instruct-v0.3 - Finished: $(date)" >> "$LOG_FILE"

# 4. Yi-1.5-9B
echo "" >> "$LOG_FILE"
echo "========================================" >> "$LOG_FILE"
echo "[4/4] Yi-1.5-9B - Started: $(date)" >> "$LOG_FILE"
echo "========================================" >> "$LOG_FILE"
python qwen1_5_llm_query.py --model-path 01-ai/Yi-1.5-9B-Chat 2>&1 | tee -a "$LOG_FILE"
echo "[4/4] Yi-1.5-9B - Finished: $(date)" >> "$LOG_FILE"

echo "" >> "$LOG_FILE"
echo "========================================" >> "$LOG_FILE"
echo "All Evaluations Completed: $(date)" >> "$LOG_FILE"
echo "========================================" >> "$LOG_FILE"
