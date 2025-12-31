# LLM Evaluation on MMAD Benchmark

Text-only LLM evaluation (no vision) as baseline for VLM comparison.

## Results (Full Dataset, 39,670 questions)

| Model | Overall | Anomaly Det. | Defect Analysis | Defect Class. | Defect Desc. | Defect Loc. | Object Analysis | Object Class. | Object Details | Object Struct. |
|-------|---------|--------------|-----------------|---------------|--------------|-------------|-----------------|---------------|----------------|----------------|
| **Qwen3-8B** | **53.06%** | 60.77% | 76.81% | 30.72% | 55.29% | 36.88% | 62.58% | 39.78% | 50.69% | 58.06% |
| DeepSeek-LLM-7B | 42.74% | 49.56% | 66.65% | 23.49% | 43.95% | 31.10% | 47.83% | 29.70% | 40.15% | 43.94% |
| GPT-4o (Azure) | 41.78% | 11.22% | 78.61% | 25.49% | 57.11% | 31.75% | 63.98% | 29.98% | 53.14% | 63.01% |
| Mistral-7B-v0.3 | 37.84% | 38.98% | 65.50% | 19.71% | 39.28% | 22.26% | 48.35% | 25.86% | 37.86% | 43.71% |
| Yi-1.5-9B-Chat | 35.33% | 39.21% | 67.38% | 6.85% | 23.61% | 21.65% | 49.64% | 32.55% | 36.38% | 45.61% |

### Key Observations

1. **Qwen3-8B achieves best overall accuracy** (53.06%) among all tested models
2. **GPT-4o shows severe Anomaly Detection weakness** (11.22%) - frequently refuses to answer without seeing images ("I cannot determine...")
3. **All models struggle with Defect Classification** (6.85% - 30.72%) - hardest category
4. **Defect Analysis is easiest** (65.50% - 78.61%) for all models
5. **Text-only LLMs provide ~35-53% baseline** - significant room for VLM improvement

## Evaluation Scripts

Location: `evaluation/examples/LLM/`

| Script | Model | Notes |
|--------|-------|-------|
| `qwen1_5_llm_query.py` | Qwen1.5, DeepSeek | `trust_remote_code=True` |
| `llama2_llm_query.py` | LLaMA, Mistral, Mixtral | `pad_token = eos_token` |
| `qwen3_llm_query.py` | Qwen3 | `enable_thinking=False` |
| `api_llm_query.py` | OpenAI, Azure, Google, Anthropic | API-based evaluation |

## Supported Models

### Open-Source Models

| Model | HuggingFace Path | Script | Status |
|-------|------------------|--------|--------|
| Qwen3-8B | `Qwen/Qwen3-8B` | `qwen3_llm_query.py` | ✅ Tested |
| DeepSeek-LLM-7B | `deepseek-ai/deepseek-llm-7b-chat` | `qwen1_5_llm_query.py` | ✅ Tested |
| Mistral-7B-v0.3 | `mistralai/Mistral-7B-Instruct-v0.3` | `llama2_llm_query.py` | ✅ Tested |
| Yi-1.5-9B-Chat | `01-ai/Yi-1.5-9B-Chat` | `qwen1_5_llm_query.py` | ✅ Tested |
| LLaMA-3.1-8B | `meta-llama/Llama-3.1-8B-Instruct` | `llama2_llm_query.py` | ⚠️ Requires HF auth |
| Mixtral-8x7B | `mistralai/Mixtral-8x7B-Instruct-v0.1` | `llama2_llm_query.py` | ⚠️ Very slow (MoE) |

### API Models

| Provider | Model | Status |
|----------|-------|--------|
| Azure OpenAI | `gpt-4o` | ✅ Tested |
| OpenAI | `gpt-4o`, `gpt-4o-mini` | Supported |
| Google | `gemini-2.0-flash`, `gemini-2.5-pro` | Supported |
| Anthropic | `claude-3-5-sonnet` | Supported |

## Usage

### Open-Source Models

```bash
cd evaluation/examples/LLM
source /mnt/mldata2/taejun/vlm-eval/mmad_env/bin/activate

# Qwen3
python qwen3_llm_query.py --model-path Qwen/Qwen3-8B

# DeepSeek
python qwen1_5_llm_query.py --model-path deepseek-ai/deepseek-llm-7b-chat

# Mistral
python llama2_llm_query.py --model-path mistralai/Mistral-7B-Instruct-v0.3

# Yi
python qwen1_5_llm_query.py --model-path 01-ai/Yi-1.5-9B-Chat

# Debug mode (100 samples)
python qwen3_llm_query.py --model-path Qwen/Qwen3-8B --debug
```

### API Models

```bash
# Azure OpenAI
export AZURE_OPENAI_API_KEY="your-key"
export AZURE_OPENAI_ENDPOINT="https://your-endpoint.openai.azure.com/"
python api_llm_query.py --provider azure --model gpt-4o

# OpenAI
export OPENAI_API_KEY="sk-..."
python api_llm_query.py --provider openai --model gpt-4o-mini

# Google Gemini
export GOOGLE_API_KEY="..."
python api_llm_query.py --provider google --model gemini-2.0-flash

# Anthropic Claude
export ANTHROPIC_API_KEY="sk-ant-..."
python api_llm_query.py --provider anthropic --model claude-3-5-sonnet-20241022
```

## Arguments

| Argument | Description |
|----------|-------------|
| `--model-path` | HuggingFace model path (local scripts) |
| `--provider` | API provider: openai, azure, google, anthropic |
| `--model` | Model name for API |
| `--debug` | Run on 100 sample images |
| `--reproduce` | Re-evaluate already processed items |

## Output

Results saved to `MMAD/results/{YYYYMMDD_HHMMSS}_{model_name}_text_only_llm[_debug]/`:
- `results.json` - Per-question detailed results
- `accuracy_summary.txt` - Accuracy by question type

## API Cost Estimates (Full Dataset)

| Model | Estimated Cost |
|-------|---------------|
| GPT-4o | ~$22 |
| GPT-4o-mini | ~$1.30 |
| Gemini 2.0 Flash | ~$0.90 |
| Gemini 2.5 Pro | ~$12 |
| Claude 3.5 Sonnet | ~$27 |

## Requirements

```bash
pip install -r /mnt/mldata2/taejun/vlm-eval/requirements.txt
```

- torch>=2.0.0
- transformers>=4.40.0
- accelerate>=0.27.0
- openai>=1.0.0 (API)
- google-generativeai>=0.3.0 (API)
- anthropic>=0.18.0 (API)
- tqdm

## Known Issues

- **LLaMA-3.1-8B**: Requires HuggingFace authentication (gated model)
- **Mixtral-8x7B**: Very slow (~30s/sample) due to MoE architecture memory bandwidth
- **GPT-4o**: Low Anomaly Detection (11.22%) due to refusal without images
- **Yi-1.5-9B**: Low Defect Classification (6.85%) due to frequent refusal responses
