"""
API-based LLM evaluation script for MMAD benchmark.
Supports OpenAI, Google (Gemini), Google Vertex AI, and Anthropic (Claude) APIs.
"""
import argparse
import json
import os
import re
import time
from datetime import datetime
from tqdm import tqdm

import sys
sys.path.append("..")
from helper.summary import caculate_accuracy_mmad

# Default instruction (same as local LLM version)
INSTRUCTION = """You are an industrial inspector who checks products by images. You should judge whether there is a defect in the query image and answer the questions about it.
Answer with the option's letter from the given choices directly."""

# 2-shot examples for LLM
FEW_SHOT_EXAMPLES = """Example 1:
Question: What kind of color tone does the surface of the object show?
A. A vivid tone.
B. A neutral tone.
C. A soft tone.
D. A dark tone.
Answer: C

Example 2:
Question: What visual effect does the surface texture create on the object?
A. It creates subtle linear patterns.
B. It makes the surface appear cloudy.
C. It produces slight color variations in certain areas.
D. It gives a smooth reflective finish.
Answer: C

Now answer the following question:
"""


def parse_answer(response_text):
    """Extract answer letter (A-E) from response."""
    pattern = re.compile(r'\b([A-E])\b')
    answers = pattern.findall(response_text)
    return answers[0] if answers else response_text.strip()[:50]


def build_prompt(question_text, options_dict):
    """Build user message content for a single question."""
    options_text = "\n".join([f"{k}. {v}" for k, v in options_dict.items()])
    content = f"{INSTRUCTION}\n\n{FEW_SHOT_EXAMPLES}Question: {question_text}\n{options_text}"
    return content


class APIClient:
    """Base class for API clients with retry logic."""

    def __init__(self, delay=0.5, max_retries=5):
        self.delay = delay
        self.max_retries = max_retries
        self.total_input_tokens = 0
        self.total_output_tokens = 0

    def call_with_retry(self, func):
        """Call function with exponential backoff retry."""
        for attempt in range(self.max_retries):
            try:
                result = func()
                time.sleep(self.delay)
                return result
            except Exception as e:
                error_str = str(e).lower()
                if "rate" in error_str or "429" in error_str or "quota" in error_str:
                    wait_time = (2 ** attempt) * 2  # Exponential backoff
                    print(f"\nRate limit hit, waiting {wait_time}s... (attempt {attempt + 1}/{self.max_retries})")
                    time.sleep(wait_time)
                elif "500" in error_str or "502" in error_str or "503" in error_str:
                    wait_time = (2 ** attempt)
                    print(f"\nServer error, waiting {wait_time}s... (attempt {attempt + 1}/{self.max_retries})")
                    time.sleep(wait_time)
                else:
                    print(f"\nAPI error: {e}")
                    return None
        print(f"\nMax retries exceeded")
        return None

    def get_cost_estimate(self):
        """Override in subclass to return cost estimate."""
        return 0.0


class OpenAIClient(APIClient):
    """OpenAI API client."""

    # Pricing per 1M tokens (as of Dec 2024)
    PRICING = {
        "gpt-4o": {"input": 2.50, "output": 10.00},
        "gpt-4o-mini": {"input": 0.15, "output": 0.60},
        "gpt-4-turbo": {"input": 10.00, "output": 30.00},
        "gpt-3.5-turbo": {"input": 0.50, "output": 1.50},
    }

    def __init__(self, model, delay=0.3):
        super().__init__(delay=delay)
        from openai import OpenAI
        self.client = OpenAI()
        self.model = model

    def generate(self, prompt):
        def _call():
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=10,
                temperature=0
            )
            self.total_input_tokens += response.usage.prompt_tokens
            self.total_output_tokens += response.usage.completion_tokens
            return response.choices[0].message.content.strip()
        return self.call_with_retry(_call)

    def get_cost_estimate(self):
        pricing = self.PRICING.get(self.model, {"input": 0, "output": 0})
        input_cost = (self.total_input_tokens / 1_000_000) * pricing["input"]
        output_cost = (self.total_output_tokens / 1_000_000) * pricing["output"]
        return input_cost + output_cost


class AzureOpenAIClient(APIClient):
    """Azure OpenAI API client."""

    def __init__(self, model, delay=0.3):
        super().__init__(delay=delay)
        from openai import AzureOpenAI
        self.client = AzureOpenAI(
            api_version=os.environ.get("AZURE_OPENAI_API_VERSION", "2024-12-01-preview"),
            azure_endpoint=os.environ.get("AZURE_OPENAI_ENDPOINT"),
            api_key=os.environ.get("AZURE_OPENAI_API_KEY")
        )
        self.model = model  # deployment name

    def generate(self, prompt):
        def _call():
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=10,
                temperature=0
            )
            self.total_input_tokens += response.usage.prompt_tokens
            self.total_output_tokens += response.usage.completion_tokens
            return response.choices[0].message.content.strip()
        return self.call_with_retry(_call)

    def get_cost_estimate(self):
        # Azure pricing varies by region/contract
        return 0.0


class GoogleClient(APIClient):
    """Google Gemini API client."""

    # Pricing per 1M tokens
    PRICING = {
        "gemini-2.0-flash-exp": {"input": 0, "output": 0},  # Free preview
        "gemini-1.5-flash": {"input": 0.075, "output": 0.30},
        "gemini-1.5-pro": {"input": 1.25, "output": 5.00},
    }

    def __init__(self, model, delay=0.5):
        super().__init__(delay=delay)
        import google.generativeai as genai
        genai.configure(api_key=os.environ.get("GOOGLE_API_KEY"))
        self.model = genai.GenerativeModel(model)
        self.model_name = model

    def generate(self, prompt):
        def _call():
            response = self.model.generate_content(
                prompt,
                generation_config={
                    "max_output_tokens": 10,
                    "temperature": 0
                }
            )
            # Estimate tokens (Gemini doesn't always return token counts)
            self.total_input_tokens += len(prompt) // 4
            self.total_output_tokens += len(response.text) // 4 if response.text else 0
            return response.text.strip() if response.text else ""
        return self.call_with_retry(_call)

    def get_cost_estimate(self):
        pricing = self.PRICING.get(self.model_name, {"input": 0, "output": 0})
        input_cost = (self.total_input_tokens / 1_000_000) * pricing["input"]
        output_cost = (self.total_output_tokens / 1_000_000) * pricing["output"]
        return input_cost + output_cost


class VertexAIClient(APIClient):
    """Google Vertex AI client for Gemini models (using service account)."""

    # Pricing per 1M tokens (Vertex AI pricing)
    PRICING = {
        "gemini-2.5-flash": {"input": 0.15, "output": 0.60},
        "gemini-2.5-flash-preview-05-20": {"input": 0.15, "output": 0.60},
        "gemini-2.0-flash": {"input": 0.10, "output": 0.40},
        "gemini-1.5-flash": {"input": 0.075, "output": 0.30},
        "gemini-1.5-pro": {"input": 1.25, "output": 5.00},
    }

    def __init__(self, model, project_id, location="us-central1", credentials_path=None, delay=0.5):
        super().__init__(delay=delay)

        # Set credentials if provided
        if credentials_path:
            os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = credentials_path

        # Use new google-genai SDK with Vertex AI backend
        os.environ["GOOGLE_CLOUD_PROJECT"] = project_id
        os.environ["GOOGLE_CLOUD_LOCATION"] = location
        os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "True"

        from google import genai
        from google.genai.types import GenerateContentConfig, ThinkingConfig

        self.client = genai.Client()
        self.model_name = model
        self.GenerateContentConfig = GenerateContentConfig
        self.ThinkingConfig = ThinkingConfig

    def generate(self, prompt):
        def _call():
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=self.GenerateContentConfig(
                    max_output_tokens=10,
                    temperature=0,
                    thinking_config=self.ThinkingConfig(thinking_budget=0)  # Disable thinking
                )
            )
            # Get token counts from usage metadata
            if hasattr(response, 'usage_metadata') and response.usage_metadata:
                self.total_input_tokens += response.usage_metadata.prompt_token_count or 0
                self.total_output_tokens += response.usage_metadata.candidates_token_count or 0
            else:
                # Fallback: estimate tokens
                self.total_input_tokens += len(prompt) // 4
                self.total_output_tokens += len(response.text) // 4 if response.text else 0
            return response.text.strip() if response.text else ""
        return self.call_with_retry(_call)

    def get_cost_estimate(self):
        pricing = self.PRICING.get(self.model_name, {"input": 0, "output": 0})
        input_cost = (self.total_input_tokens / 1_000_000) * pricing["input"]
        output_cost = (self.total_output_tokens / 1_000_000) * pricing["output"]
        return input_cost + output_cost


class AnthropicClient(APIClient):
    """Anthropic Claude API client."""

    # Pricing per 1M tokens
    PRICING = {
        "claude-3-5-sonnet-20241022": {"input": 3.00, "output": 15.00},
        "claude-3-5-haiku-20241022": {"input": 0.80, "output": 4.00},
        "claude-3-opus-20240229": {"input": 15.00, "output": 75.00},
        "claude-3-sonnet-20240229": {"input": 3.00, "output": 15.00},
        "claude-3-haiku-20240307": {"input": 0.25, "output": 1.25},
    }

    def __init__(self, model, delay=0.5):
        super().__init__(delay=delay)
        from anthropic import Anthropic
        self.client = Anthropic()
        self.model = model

    def generate(self, prompt):
        def _call():
            response = self.client.messages.create(
                model=self.model,
                max_tokens=10,
                messages=[{"role": "user", "content": prompt}]
            )
            self.total_input_tokens += response.usage.input_tokens
            self.total_output_tokens += response.usage.output_tokens
            return response.content[0].text.strip()
        return self.call_with_retry(_call)

    def get_cost_estimate(self):
        pricing = self.PRICING.get(self.model, {"input": 0, "output": 0})
        input_cost = (self.total_input_tokens / 1_000_000) * pricing["input"]
        output_cost = (self.total_output_tokens / 1_000_000) * pricing["output"]
        return input_cost + output_cost


def get_client(provider, model, project_id=None, location=None, credentials_path=None):
    """Factory function to create API client."""
    if provider == "openai":
        return OpenAIClient(model)
    elif provider == "azure":
        return AzureOpenAIClient(model)
    elif provider == "google":
        return GoogleClient(model)
    elif provider == "vertex":
        if not project_id:
            raise ValueError("--project-id is required for Vertex AI")
        return VertexAIClient(
            model,
            project_id=project_id,
            location=location or "us-central1",
            credentials_path=credentials_path
        )
    elif provider == "anthropic":
        return AnthropicClient(model)
    else:
        raise ValueError(f"Unknown provider: {provider}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", type=str, required=True,
                        choices=["openai", "azure", "google", "vertex", "anthropic"],
                        help="API provider")
    parser.add_argument("--model", type=str, required=True,
                        help="Model name (e.g., gpt-4o, gemini-2.5-flash-preview-05-20, claude-3-5-sonnet-20241022)")
    parser.add_argument("--reproduce", action="store_true",
                        help="Re-evaluate already processed images")
    parser.add_argument("--debug", action="store_true",
                        help="Run on subset of data (100 images)")
    # Vertex AI specific arguments
    parser.add_argument("--project-id", type=str,
                        help="GCP project ID (required for vertex provider)")
    parser.add_argument("--location", type=str, default="us-central1",
                        help="GCP region (default: us-central1)")
    parser.add_argument("--credentials", type=str,
                        help="Path to service account JSON key file (or set GOOGLE_APPLICATION_CREDENTIALS env var)")
    args = parser.parse_args()

    # Initialize API client
    print(f"Initializing {args.provider} client with model: {args.model}")
    client = get_client(
        args.provider,
        args.model,
        project_id=args.project_id,
        location=args.location,
        credentials_path=args.credentials
    )

    # Setup paths
    model_name = args.model.replace("/", "_")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    experiment_name = f"{timestamp}_{model_name}_text_only_api"
    if args.debug:
        experiment_name += "_debug"

    result_dir = os.path.join("../../../results", experiment_name)
    os.makedirs(result_dir, exist_ok=True)
    result_path = os.path.join(result_dir, "results.json")
    accuracy_path = os.path.join(result_dir, "accuracy_summary.txt")
    print(f"Results will be saved to: {result_dir}/")

    # Load existing results
    if os.path.exists(result_path) and not args.reproduce:
        with open(result_path, "r") as f:
            result_data = json.load(f)
        all_answers = result_data.get("results", [])
    else:
        all_answers = []
    existing_keys = {(a["image"], a["question"]) for a in all_answers}

    # Load dataset
    cfg = {
        "data_path": "../../../dataset/MMAD",
        "json_path": "../../../dataset/MMAD/mmad.json"
    }
    with open(cfg["json_path"], "r") as f:
        dataset = json.load(f)

    # Debug mode: sample subset
    sample_keys = list(dataset.keys())
    if args.debug:
        import random
        random.seed(42)
        sample_keys = random.sample(sample_keys, min(100, len(sample_keys)))

    # Evaluation loop
    processed_count = 0
    for image_path in tqdm(sample_keys):
        text_gt = dataset[image_path]
        conversations = text_gt.get("conversation", [])
        if not conversations:
            continue

        for qa in conversations:
            question_text = qa["Question"]
            options = qa["Options"]
            correct_answer = qa["Answer"]
            question_type = qa["type"]

            # Skip if already processed
            if (image_path, question_text) in existing_keys and not args.reproduce:
                continue

            # Build prompt and call API
            prompt = build_prompt(question_text, options)
            response = client.generate(prompt)

            if response is None:
                predicted = "ERROR"
                is_correct = False
            else:
                predicted = parse_answer(response)
                is_correct = (predicted == correct_answer)

            all_answers.append({
                "image": image_path,
                "question": question_text,
                "question_type": question_type,
                "options": options,
                "ground_truth": correct_answer,
                "prediction": predicted,
                "is_correct": is_correct
            })

        # Print cost estimate every 100 images
        processed_count += 1
        if processed_count % 100 == 0:
            print(f"\n[Cost Update] Images: {processed_count}/{len(sample_keys)} | "
                  f"Input: {client.total_input_tokens:,} | Output: {client.total_output_tokens:,} | "
                  f"Est. Cost: ${client.get_cost_estimate():.4f}")

        # Save periodically with metadata
        result_data = {
            "metadata": {
                "provider": args.provider,
                "model": args.model,
                "mode": "text_only_api",
                "debug": args.debug,
                "num_samples": len(sample_keys),
                "few_shot_examples": 2,
                "total_input_tokens": client.total_input_tokens,
                "total_output_tokens": client.total_output_tokens,
                "estimated_cost_usd": client.get_cost_estimate()
            },
            "results": all_answers
        }
        with open(result_path, "w") as f:
            json.dump(result_data, f, indent=2, ensure_ascii=False)

    # Calculate and print accuracy summary
    summary_lines = []
    summary_lines.append("=== Final Results ===")
    summary_lines.append(f"Provider: {args.provider}")
    summary_lines.append(f"Model: {args.model}")
    summary_lines.append(f"Total Input Tokens: {client.total_input_tokens:,}")
    summary_lines.append(f"Total Output Tokens: {client.total_output_tokens:,}")
    summary_lines.append(f"Estimated Cost: ${client.get_cost_estimate():.4f}")
    summary_lines.append("")

    correct_by_type = {}
    total_by_type = {}
    for ans in all_answers:
        qtype = ans["question_type"]
        correct_by_type[qtype] = correct_by_type.get(qtype, 0) + (1 if ans["is_correct"] else 0)
        total_by_type[qtype] = total_by_type.get(qtype, 0) + 1

    for qtype in sorted(total_by_type.keys()):
        acc = correct_by_type[qtype] / total_by_type[qtype] * 100
        summary_lines.append(f"{qtype}: {acc:.2f}% ({correct_by_type[qtype]}/{total_by_type[qtype]})")

    total_correct = sum(correct_by_type.values())
    total_count = sum(total_by_type.values())
    summary_lines.append(f"\nOverall: {total_correct/total_count*100:.2f}% ({total_correct}/{total_count})")

    # Print and save accuracy summary
    print("\n" + "\n".join(summary_lines))
    with open(accuracy_path, "w") as f:
        f.write("\n".join(summary_lines))
    print(f"\nResults saved to: {result_dir}/")


if __name__ == "__main__":
    main()
