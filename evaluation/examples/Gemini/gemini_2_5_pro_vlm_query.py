"""
Gemini 2.5 Pro VLM evaluation script for MMAD benchmark.
Supports Google Cloud Service Account authentication via Vertex AI.

This script evaluates Vision-Language Model (VLM) on industrial anomaly detection QA
with image inputs.

Requirements:
    pip install google-cloud-aiplatform pillow tqdm

Usage:
    # Set credentials path
    export GOOGLE_APPLICATION_CREDENTIALS="/path/to/service_account.json"

    # Run evaluation
    python gemini_2_5_pro_vlm_query.py --few_shot_model 1
    python gemini_2_5_pro_vlm_query.py --few_shot_model 1 --debug  # 100 samples
"""
import argparse
import base64
import json
import os
import re
import time
from datetime import datetime
from difflib import get_close_matches
from io import BytesIO

import cv2
from PIL import Image
from tqdm import tqdm

import sys
sys.path.append("..")
from helper.summary import caculate_accuracy_mmad

# Vertex AI imports
import vertexai
from vertexai.generative_models import GenerativeModel, Part, Image as VertexImage

# Default instruction
INSTRUCTION = """You are an industrial inspector who checks products by images. You should judge whether there is a defect in the query image and answer the questions about it.
Answer with the option's letter from the given choices directly.

Finally, you should output an answer list for every question, such as:
1. Answer: B.
2. Answer: B.
3. Answer: A.
...
"""


def get_mime_type(image_path):
    """Get MIME type based on file extension."""
    ext = image_path.lower()
    if ext.endswith(".png"):
        return "image/png"
    elif ext.endswith(".jpeg") or ext.endswith(".jpg"):
        return "image/jpeg"
    else:
        return "image/png"


def load_image_as_part(image_path, max_size=(512, 512)):
    """Load image and convert to Vertex AI Part format."""
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Failed to load image: {image_path}")

    # Resize image
    height, width = image.shape[:2]
    scale = min(max_size[0] / width, max_size[1] / height, 1.0)
    if scale < 1.0:
        new_width, new_height = int(width * scale), int(height * scale)
        image = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)

    # Convert BGR to RGB
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Convert to bytes
    pil_image = Image.fromarray(image_rgb)
    buffer = BytesIO()
    pil_image.save(buffer, format="JPEG", quality=85)
    image_bytes = buffer.getvalue()

    return Part.from_data(image_bytes, mime_type="image/jpeg")


def parse_answer(response_text):
    """Extract answer letters (A-E) from response."""
    pattern = re.compile(r'\b([A-E])\b')
    answers = pattern.findall(response_text)
    return answers


def parse_single_answer(response_text):
    """Extract single answer letter (A-E) from response."""
    answers = parse_answer(response_text)
    return answers[-1] if answers else response_text.strip()[:50]


class GeminiVLMQuery:
    """Gemini VLM Query handler for MMAD evaluation."""

    def __init__(self, model, image_path, text_gt, few_shot=None,
                 visualization=False, max_retries=5):
        self.model = model
        self.image_path = image_path
        self.text_gt = text_gt
        self.few_shot = few_shot or []
        self.visualization = visualization
        self.max_retries = max_retries
        self.max_image_size = (512, 512)

    def parse_conversation(self, text_gt):
        """Parse QA conversation from ground truth data."""
        questions = []
        answers = []

        for key in text_gt.keys():
            if key.startswith("conversation"):
                conversation = text_gt[key]
                for i, qa in enumerate(conversation):
                    options_items = list(qa['Options'].items())
                    options_text = "\n".join([f"{k}. {v}" for k, v in options_items])

                    questions.append({
                        "type": "text",
                        "text": f"Question: {qa['Question']}\n{options_text}",
                        "question_type": qa.get("type", "Unknown")
                    })
                    answers.append(qa['Answer'])
                break

        return questions, answers

    def send_request(self, contents):
        """Send request to Gemini API with retry logic."""
        retry_delay = 1

        for attempt in range(self.max_retries):
            try:
                response = self.model.generate_content(
                    contents,
                    generation_config={
                        "max_output_tokens": 256,
                        "temperature": 0
                    }
                )
                return response.text if response.text else ""
            except Exception as e:
                error_str = str(e).lower()
                if "429" in error_str or "quota" in error_str or "rate" in error_str:
                    wait_time = retry_delay * (2 ** attempt)
                    print(f"\nRate limit hit, waiting {wait_time}s... (attempt {attempt + 1}/{self.max_retries})")
                    time.sleep(wait_time)
                elif "500" in error_str or "503" in error_str:
                    wait_time = retry_delay * (2 ** attempt)
                    print(f"\nServer error, waiting {wait_time}s... (attempt {attempt + 1}/{self.max_retries})")
                    time.sleep(wait_time)
                else:
                    print(f"\nAPI error: {e}")
                    if attempt < self.max_retries - 1:
                        time.sleep(retry_delay)
                    else:
                        return None

        print("Max retries exceeded")
        return None

    def build_query(self, question_list):
        """Build multimodal query with images and questions."""
        contents = []

        # Add few-shot normal samples
        if self.few_shot:
            contents.append(Part.from_text(
                f"The first {len(self.few_shot)} image(s) show normal samples, "
                "which can be used as templates for comparison."
            ))
            for ref_path in self.few_shot:
                contents.append(load_image_as_part(ref_path, self.max_image_size))

        # Add query image
        contents.append(Part.from_text("The following image is the query image to inspect:"))
        contents.append(load_image_as_part(self.image_path, self.max_image_size))

        # Add instruction and questions
        question_text = "\n".join([q["text"] for q in question_list])
        contents.append(Part.from_text(
            f"{INSTRUCTION}\n\nFollowing is the question list:\n{question_text}"
        ))

        return contents

    def generate_answer(self):
        """Generate answers for all questions about the image."""
        questions, answers = self.parse_conversation(self.text_gt)
        if not questions or not answers:
            return questions, answers, None

        # First question (anomaly detection) - ask separately
        first_contents = self.build_query([questions[0]])
        first_response = self.send_request(first_contents)

        if first_response is None:
            return questions, answers, None

        if self.visualization:
            print(f"\nFirst question response: {first_response}")

        first_answer = parse_answer(first_response)
        gpt_answers = [first_answer[-1] if first_answer else ""]

        # Remaining questions - ask together
        if len(questions) > 1:
            remaining_contents = self.build_query(questions[1:])
            remaining_response = self.send_request(remaining_contents)

            if remaining_response is None:
                return questions, answers, None

            if self.visualization:
                print(f"Remaining questions response: {remaining_response}")

            remaining_answers = parse_answer(remaining_response)

            # Match answers to questions
            for i in range(len(questions) - 1):
                if i < len(remaining_answers):
                    gpt_answers.append(remaining_answers[i])
                else:
                    gpt_answers.append("")

        return questions, answers, gpt_answers


def main():
    parser = argparse.ArgumentParser(description="Gemini 2.5 Pro VLM evaluation on MMAD")
    parser.add_argument("--project-id", type=str, default="lauren-staging",
                        help="Google Cloud project ID")
    parser.add_argument("--location", type=str, default="us-central1",
                        help="Vertex AI location")
    parser.add_argument("--model-name", type=str, default="gemini-2.5-pro-preview-06-05",
                        help="Gemini model name")
    parser.add_argument("--few_shot_model", type=int, default=1,
                        help="Number of normal sample templates")
    parser.add_argument("--similar_template", action="store_true",
                        help="Use similar templates instead of random")
    parser.add_argument("--reproduce", action="store_true",
                        help="Re-evaluate already processed images")
    parser.add_argument("--debug", action="store_true",
                        help="Run on subset of data (100 images)")
    parser.add_argument("--visualization", action="store_true",
                        help="Print detailed responses")
    args = parser.parse_args()

    # Initialize Vertex AI
    print(f"Initializing Vertex AI...")
    print(f"  Project: {args.project_id}")
    print(f"  Location: {args.location}")
    print(f"  Model: {args.model_name}")

    # Check for credentials
    creds_path = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
    if creds_path:
        print(f"  Credentials: {creds_path}")
    else:
        print("  WARNING: GOOGLE_APPLICATION_CREDENTIALS not set!")
        print("  Set it with: export GOOGLE_APPLICATION_CREDENTIALS='/path/to/service_account.json'")

    vertexai.init(project=args.project_id, location=args.location)
    model = GenerativeModel(args.model_name)

    # Setup result paths
    model_display_name = args.model_name.replace("/", "_").replace("-", "_")
    if args.similar_template:
        model_display_name += "_similar_template"

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    experiment_name = f"{timestamp}_{model_display_name}_{args.few_shot_model}shot_vlm"
    if args.debug:
        experiment_name += "_debug"

    result_dir = os.path.join("../../../results", experiment_name)
    os.makedirs(result_dir, exist_ok=True)
    result_path = os.path.join(result_dir, "results.json")
    answers_json_path = os.path.join(result_dir, "answers.json")
    print(f"\nResults will be saved to: {result_dir}/")

    # Load existing results
    all_answers_json = []
    if os.path.exists(answers_json_path) and not args.reproduce:
        with open(answers_json_path, "r") as f:
            all_answers_json = json.load(f)
    existing_images = {a["image"] for a in all_answers_json}

    # Load dataset
    cfg = {
        "data_path": "../../../dataset/MMAD",
        "json_path": "../../../dataset/MMAD/mmad.json"
    }

    print(f"Loading dataset from: {cfg['json_path']}")
    with open(cfg["json_path"], "r") as f:
        dataset = json.load(f)

    # Sample for debug mode
    sample_keys = list(dataset.keys())
    if args.debug:
        import random
        random.seed(42)
        sample_keys = random.sample(sample_keys, min(100, len(sample_keys)))
        print(f"Debug mode: using {len(sample_keys)} samples")
    else:
        print(f"Full evaluation: {len(sample_keys)} images")

    # Statistics
    total_correct = 0
    total_questions = 0

    # Evaluation loop
    for data_id, image_path in enumerate(tqdm(sample_keys, desc="Evaluating")):
        # Skip if already processed
        if image_path in existing_images and not args.reproduce:
            continue

        text_gt = dataset[image_path]

        # Select few-shot templates
        if args.similar_template:
            few_shot = text_gt.get("similar_templates", [])[:args.few_shot_model]
        else:
            few_shot = text_gt.get("random_templates", [])[:args.few_shot_model]

        # Build full paths
        rel_image_path = os.path.join(cfg["data_path"], image_path)
        rel_few_shot = [os.path.join(cfg["data_path"], p) for p in few_shot]

        # Create query and generate answers
        query = GeminiVLMQuery(
            model=model,
            image_path=rel_image_path,
            text_gt=text_gt,
            few_shot=rel_few_shot,
            visualization=args.visualization
        )

        questions, answers, gpt_answers = query.generate_answer()

        if gpt_answers is None or len(gpt_answers) != len(answers):
            print(f"\nError at {image_path}")
            continue

        # Calculate accuracy for this image
        correct = sum(1 for a, g in zip(answers, gpt_answers) if a == g)
        accuracy = correct / len(answers)
        total_correct += correct
        total_questions += len(answers)

        if args.visualization:
            print(f"\nImage: {image_path}")
            print(f"Accuracy: {accuracy:.2%} ({correct}/{len(answers)})")

        # Get question types
        questions_type = [q.get("question_type", "Unknown") for q in questions]

        # Store results
        for q, a, ga, qt in zip(questions, answers, gpt_answers, questions_type):
            all_answers_json.append({
                "image": image_path,
                "question": q,
                "question_type": qt,
                "correct_answer": a,
                "gpt_answer": ga
            })

        # Save periodically
        if data_id % 10 == 0 or data_id == len(sample_keys) - 1:
            with open(answers_json_path, "w") as f:
                json.dump(all_answers_json, f, indent=2, ensure_ascii=False)

            # Save metadata
            result_data = {
                "metadata": {
                    "project_id": args.project_id,
                    "model": args.model_name,
                    "few_shot": args.few_shot_model,
                    "similar_template": args.similar_template,
                    "debug": args.debug,
                    "total_images": len(sample_keys),
                    "processed_images": data_id + 1
                },
                "current_accuracy": total_correct / total_questions if total_questions > 0 else 0
            }
            with open(result_path, "w") as f:
                json.dump(result_data, f, indent=2)

    # Final summary
    print("\n" + "=" * 50)
    print("Evaluation Complete!")
    print("=" * 50)

    if total_questions > 0:
        print(f"Overall Accuracy: {total_correct / total_questions:.2%} ({total_correct}/{total_questions})")

    # Calculate detailed accuracy
    print("\nCalculating detailed accuracy breakdown...")
    caculate_accuracy_mmad(answers_json_path)

    print(f"\nResults saved to: {result_dir}/")


if __name__ == "__main__":
    main()
