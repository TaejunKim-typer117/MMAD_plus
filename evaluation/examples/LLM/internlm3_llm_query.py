"""
InternLM3 LLM evaluation script for MMAD benchmark.
This script evaluates pure LLM (no vision) on industrial anomaly detection QA.

Requirements:
- transformers >= 4.48

Usage:
    python internlm3_llm_query.py --model-path internlm/internlm3-8b-instruct --debug
    python internlm3_llm_query.py --model-path internlm/internlm3-8b-instruct
"""
import argparse
import json
import os
import re
import torch
from datetime import datetime
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

import sys
sys.path.append("..")
from helper.summary import caculate_accuracy_mmad

# Default instruction (same as VLM version)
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
    return answers[-1] if answers else response_text.strip()


def build_prompt(question_text, options_dict):
    """Build user message content for a single question."""
    options_text = "\n".join([f"{k}. {v}" for k, v in options_dict.items()])
    content = f"{INSTRUCTION}\n\n{FEW_SHOT_EXAMPLES}Question: {question_text}\n{options_text}"
    return content


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default="internlm/internlm3-8b-instruct")
    parser.add_argument("--reproduce", action="store_true", help="Re-evaluate already processed images")
    parser.add_argument("--debug", action="store_true", help="Run on subset of data")
    args = parser.parse_args()

    # Load model and tokenizer
    torch.manual_seed(1234)
    print(f"Loading model: {args.model_path}")

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        trust_remote_code=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True
    ).eval()

    # Setup paths - save to MMAD/results/{timestamp}_{experiment_name}/
    model_name = os.path.basename(args.model_path.rstrip('/'))
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    experiment_name = f"{timestamp}_{model_name}_text_only_llm"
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

            # Build prompt using chat template
            user_content = build_prompt(question_text, options)
            messages = [{"role": "user", "content": user_content}]

            # InternLM3 uses apply_chat_template
            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )

            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=10,
                    do_sample=False,
                    temperature=1.0,
                    repetition_penalty=1.005,
                    pad_token_id=tokenizer.eos_token_id
                )

            response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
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

        # Save periodically with metadata
        result_data = {
            "metadata": {
                "model": args.model_path,
                "mode": "text_only_llm",
                "debug": args.debug,
                "num_samples": len(sample_keys),
                "few_shot_examples": 2
            },
            "results": all_answers
        }
        with open(result_path, "w") as f:
            json.dump(result_data, f, indent=2, ensure_ascii=False)

    # Calculate and print accuracy summary
    summary_lines = []
    summary_lines.append("=== Final Results ===")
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
