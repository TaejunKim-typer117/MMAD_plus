import argparse
import base64
import json

import requests
import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
# Set environment variable export HF_HOME=~/.cache/huggingface
os.environ["HF_HOME"] = "~/.cache/huggingface"
import time
import random
import re
import pandas as pd
import torch
from tqdm import tqdm
import sys
import logging

from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info

sys.path.append("..")
from helper.summary import caculate_accuracy_mmad
from GPT4.gpt4v import GPT4Query, instruction
# from LLaVA_Query.llava_query import LLaVAQuery


# sys.path.append("../../LLaVA")

sys.path.append("../")

# Penalty mode instruction for datasets with "Insufficient model confidence" option
penalty_instruction = """
Scoring: Correct (+1), "Insufficient model confidence" (0), Wrong (-1).

"Insufficient model confidence" means you admit your reasoning/perception ability is not sufficient to confidently identify the answer—not that the image lacks information.

If you are uncertain, choose "Insufficient model confidence" rather than guessing. Wrong answers are penalized.
"""

# Descriptive mode instruction for exhaustive low-level visual description
descriptive_instruction = """Provide an exhaustive low-level visual description of the image. Your goal is maximum coverage: include all visible components, even small, subtle, or secondary details. Constraints: Do not use semantic object names or categories (e.g., "building", "person", "car", "tree", "sky"). Do not infer function, identity, or intent. Describe only what is directly visible using low-level attributes: shape, color, texture, material appearance, edges, corners, lighting, shadows, reflections, patterns, repetition, orientation, relative position, occlusion, and size ratios. Procedure: Start with the largest regions and dominant shapes. Then enumerate all smaller parts you can see, from left-to-right and top-to-bottom, including tiny marks, holes, seams, highlights, and irregularities. If any region is visually ambiguous, state that it is ambiguous and describe its appearance without naming it. Be specific and detailed. Prefer many short, concrete observations over a few high-level sentences."""


class QwenQuery(GPT4Query):
    def __init__(self, image_path, text_gt, processor, model, few_shot=[], visualization=False, domain_knowledge=None, args=None):
        super(QwenQuery, self).__init__(image_path, text_gt, few_shot, visualization)
        self.processor = processor
        self.model = model
        self.domain_knowledge = domain_knowledge
        self.args = args

    def _print_messages_verbose(self, messages, label=""):
        """Print messages for verbose mode, excluding image content."""
        print(f"\n{'='*60}")
        print(f"[{label}] Messages Structure (text only)")
        print('='*60)
        for idx, msg in enumerate(messages):
            role = msg.get("role", "unknown")
            content = msg.get("content", "")
            print(f"\n--- Message {idx+1} [{role.upper()}] ---")
            if isinstance(content, str):
                print(content)
            elif isinstance(content, list):
                for item in content:
                    if isinstance(item, dict):
                        if item.get("type") == "text":
                            print(item.get("text", ""))
                        elif item.get("type") == "image":
                            print(f"[IMAGE: {item.get('image', 'N/A')}]")
                    else:
                        print(item)
            else:
                print(content)
        print('='*60 + "\n")

    def _run_inference(self, messages, verbose_label=""):
        """Helper method to run model inference on messages."""
        if self.args.verbose:
            self._print_messages_verbose(messages, verbose_label)

        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, add_vision_id=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        inputs = inputs.to("cuda")
        generated_ids = self.model.generate(**inputs, max_new_tokens=self.args.max_new_tokens)
        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        response = self.processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]

        if self.args.verbose:
            print(f"[{verbose_label}] Response:")
            print(response)
            print()

        return response

    def generate_answer(self):
        questions, answers = self.parse_conversation(self.text_gt)
        if questions == [] or answers == []:
            return questions, answers, None

        gpt_answers = []
        messages = []  # For record_history mode
        descriptive_text = None  # Store descriptive text for injection into Q1

        # Descriptive mode: first generate exhaustive visual description (image + descriptive prompt only)
        # Step 0 is triggered by either --descriptive or --descriptive_only
        if self.args.descriptive or self.args.descriptive_only:
            descriptive_content = [
                {"type": "image", "image": self.image_path},
                {"type": "text", "text": descriptive_instruction}
            ]
            descriptive_messages = [
                {
                    "role": "user",
                    "content": descriptive_content,
                }
            ]
            descriptive_text = self._run_inference(descriptive_messages, verbose_label="Descriptive")
            # Note: descriptive_messages is NOT added to history
            # descriptive_text will be injected into Q1's query instead

        for i in range(len(questions)):
            part_questions = questions[i:i + 1]
            if self.args.record_history:
                if i == 0:
                    # First question: include full context (instruction + image + question)
                    # If descriptive mode, inject descriptive_text after image
                    content = self.get_query(part_questions, descriptive_text=descriptive_text)
                    messages = [
                        {
                            "role": "user",
                            "content": content,
                        }
                    ]
                else:
                    # Subsequent questions: add previous response and new question to history
                    messages.append({
                        "role": "assistant",
                        "content": response
                    })
                    messages.append({
                        "role": "user",
                        "content": part_questions
                    })
            else:
                # Without record_history: each question gets full context including description
                content = self.get_query(part_questions, descriptive_text=descriptive_text)
                messages = [
                    {
                        "role": "user",
                        "content": content,
                    }
                ]

            # Run inference
            response = self._run_inference(messages, verbose_label=f"VQA Q{i+1}")

            gpt_answer = self.parse_answer(response, part_questions[0]['options'])
            if len(gpt_answer) == 0:
                gpt_answer.append(response)
                logging.error(f"No matching answer at {self.image_path}: {part_questions}")
            gpt_answers.append(gpt_answer[-1])

        return questions, answers, gpt_answers


    def get_query(self, conversation, descriptive_text=None):
        incontext = []
        if self.domain_knowledge:
            incontext.append({
                "type": "text",
                "text": f"Following is the domain knowledge which contains some type of defect and the normal object characteristics: \n {self.domain_knowledge}"
            })
        if self.few_shot:
            incontext.append({
                "type": "text",
                "text": f"Following is/are {len(self.few_shot)} image of normal sample, which can be used as a template to compare the image being queried."
            })
        for ref_image_path in self.few_shot:
            ref_image = cv2.imread(ref_image_path)
            if self.visualization:
                self.visualize_image(ref_image)
            # ref_base64_image = self.encode_image_to_base64(ref_image)
            incontext.append({
                "type": "image",
                "image": ref_image_path
                })

        image = cv2.imread(self.image_path)
        if self.visualization:
            self.visualize_image(image)
        # base64_image = self.encode_image_to_base64(image)

        if self.visualization:
            print(conversation)

        # Build penalty mode instruction if enabled
        penalty_context = []
        if self.args and self.args.penalty_mode:
            penalty_context.append({
                "type": "text",
                "text": penalty_instruction
            })

        # Build descriptive context if provided
        descriptive_context = []
        if descriptive_text:
            descriptive_context.append({
                "type": "text",
                "text": f"Description of the image: {descriptive_text}"
            })

        # Build image context (omit if descriptive_only mode)
        if self.args and self.args.descriptive_only and descriptive_text:
            # descriptive_only: use only text description, no image
            image_context = []
        else:
            image_context = [
                {"type": "text", "text": f"Following is the query image: "},
                {"type": "image", "image": self.image_path},
            ]

        # 构建查询
        payload = [
            {"type": "text", "text": instruction},
        ] + penalty_context + [
            {"type": "text", "text": f"Answer with the option's letter from the given choices directly! "}
        ] + incontext + image_context + descriptive_context + [
            {"type": "text", "text": f"Following is the question list: "}
        ] + conversation

        return payload


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default="Qwen2-VL/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--few_shot_model", type=int, default=1)
    parser.add_argument("--reproduce", action="store_true")
    parser.add_argument("--similar_template", action="store_true")
    parser.add_argument("--record_history", action="store_true")
    parser.add_argument("--domain_knowledge", action="store_true")
    parser.add_argument("--domain_knowledge_path", type=str, default="../../../dataset/MMAD/domain_knowledge.json")
    parser.add_argument("--debug", type=int, default=0, help="Run on subset of N images for testing (0 = disabled, e.g., --debug 100)")
    parser.add_argument("--data_path", type=str, default="../../../dataset/MMAD", help="Path to MMAD dataset directory")
    parser.add_argument("--data_json", type=str, default="../../../dataset/MMAD/mmad.json", help="Path to mmad.json file")
    parser.add_argument("--penalty_mode", action="store_true", help="Enable penalty scoring instruction for datasets with 'Insufficient model confidence' option")
    parser.add_argument("--max_new_tokens", type=int, default=512, help="Maximum number of tokens to generate (128 for simple answers, 512-1024 for CoT reasoning)")
    parser.add_argument("--descriptive", action="store_true", help="Enable descriptive mode: generate image description (step 0) and use image+description for VQA")
    parser.add_argument("--descriptive_only", action="store_true", help="Generate image description (step 0) but use only description for VQA (no image)")
    parser.add_argument("--verbose", action="store_true", help="Print full conversation messages (text only, excluding images) for debugging")

    args = parser.parse_args()

    # --descriptive and --descriptive_only are mutually exclusive
    if args.descriptive and args.descriptive_only:
        parser.error("--descriptive and --descriptive_only are mutually exclusive")

    torch.manual_seed(1234)
    model_path = args.model_path

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype="auto",
        attn_implementation="flash_attention_2",
        device_map="auto",
    )
    # The default range for the number of visual tokens per image in the model is 4-16384. You can set min_pixels and max_pixels according to your needs, such as a token count range of 256-1280, to balance speed and memory usage.
    min_pixels = 64*28*28
    max_pixels = 1280*28*28
    processor = AutoProcessor.from_pretrained(model_path, min_pixels=min_pixels, max_pixels=max_pixels)

    model_name = os.path.split(model_path.rstrip('/'))[-1]
    # Add dataset json filename (without extension)
    data_json_name = os.path.splitext(os.path.basename(args.data_json))[0]
    model_name = model_name + f"_{data_json_name}"
    if args.similar_template:
        model_name = model_name + "_Similar_template"
    if args.debug > 0:
        model_name = model_name + f"_Debug{args.debug}"
    if args.domain_knowledge:
        model_name = model_name + "_Domain_knowledge"
        with open(args.domain_knowledge_path, "r") as file:
            all_domain_knowledge = json.load(file)
    if args.penalty_mode:
        model_name = model_name + "_Penalty"
    if args.record_history:
        model_name = model_name + "_Record_history"
    if args.descriptive:
        model_name = model_name + "_Descriptive"
    elif args.descriptive_only:
        model_name = model_name + "_Descriptive_only"

    answers_json_path = f"result/answers_{args.few_shot_model}_shot_{model_name}.json"
    if not os.path.exists("result"):
        os.makedirs("result")
    print(f"Answers will be saved at {answers_json_path}")
    # 用于存储所有答案
    if os.path.exists(answers_json_path):
        with open(answers_json_path, "r") as file:
            all_answers_json = json.load(file)
    else:
        all_answers_json = []

    existing_images = [a["image"] for a in all_answers_json]

    with open(args.data_json, "r") as file:
        chat_ad = json.load(file)

    # Debug mode: sample subset
    if args.debug > 0:
        random.seed(8)
        sample_keys = random.sample(list(chat_ad.keys()), min(args.debug, len(chat_ad)))
    else:
        sample_keys = list(chat_ad.keys())

    # Cumulative accuracy tracking
    total_correct = 0
    total_questions = 0

    for image_path in tqdm(sample_keys):
        if image_path in existing_images and not args.reproduce:
            continue
        text_gt = chat_ad[image_path]
        if args.similar_template:
            few_shot = text_gt["similar_templates"][:args.few_shot_model]
        else:
            few_shot = text_gt["random_templates"][:args.few_shot_model]

        rel_image_path = os.path.join(args.data_path, image_path)
        rel_few_shot = [os.path.join(args.data_path, path) for path in few_shot]
        if args.domain_knowledge:
            dataset_name = image_path.split("/")[0].replace("DS-MVTec", "MVTec").replace("MVTec-AD", "MVTec")
            object_name = image_path.split("/")[1]
            domain_knowledge = '\n'.join(all_domain_knowledge[dataset_name][object_name].values())
        else:
            domain_knowledge = None
        qwenquery = QwenQuery(image_path=rel_image_path, text_gt=text_gt,
                           processor=processor, model=model, few_shot=rel_few_shot, visualization=False, domain_knowledge=domain_knowledge, args=args)
        questions, answers, gpt_answers = qwenquery.generate_answer()
        if gpt_answers is None or len(gpt_answers) != len(answers):
            print(f"Error at {image_path}")
            continue
        correct = 0
        for i, answer in enumerate(answers):
            if gpt_answers[i] == answer:
                correct += 1
        accuracy = correct / len(answers)

        # Update cumulative stats
        total_correct += correct
        total_questions += len(answers)
        cumulative_accuracy = total_correct / total_questions

        # Calculate 95% Wilson score confidence interval
        n = total_questions
        p = cumulative_accuracy
        z = 1.96
        denom = 1 + z**2 / n
        center = (p + z**2 / (2 * n)) / denom
        margin = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
        ci_lower = max(0, center - margin) * 100
        ci_upper = min(1, center + margin) * 100

        print(f"Acc: {accuracy:.2f} | Cum: {cumulative_accuracy*100:.2f}% [{ci_lower:.2f}-{ci_upper:.2f}] ({total_correct}/{total_questions})", flush=True)

        questions_type = [conversion["type"] for conversion in text_gt["conversation"]]
        # 更新答案记录
        for q, a, ga, qt in zip(questions, answers, gpt_answers, questions_type):
            answer_entry = {
                "image": image_path,
                "question": q,
                "question_type": qt,
                "correct_answer": a,
                "gpt_answer": ga
            }

            all_answers_json.append(answer_entry)

        # 保存答案为JSON
        with open(answers_json_path, "w") as file:
            json.dump(all_answers_json, file, indent=4)

    caculate_accuracy_mmad(answers_json_path)
