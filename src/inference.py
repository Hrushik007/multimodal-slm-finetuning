"""
Standalone inference script for Qwen2-VL-2B fine-tuned on ChartQA.

This script demonstrates how to:
1. Download the fine-tuned model from Hugging Face
2. Run inference on chart images
3. (Optional) Load and merge LoRA adapters instead of the full model

Usage:
    # Using the merged model (recommended):
    python inference.py --image chart.png --question "What is the highest value?"

    # Using LoRA adapters:
    python inference.py --image chart.png --question "What is the highest value?" --use-adapters

    # Using a ChartQA test example:
    python inference.py --example-index 0

Requirements:
    pip install transformers accelerate peft bitsandbytes qwen-vl-utils pillow datasets
"""

import argparse
import torch
from PIL import Image
from transformers import Qwen2VLForConditionalGeneration, Qwen2VLProcessor, BitsAndBytesConfig


# ============================================================
# CONFIGURATION
# ============================================================
# Change these to your Hugging Face model repositories
HF_USERNAME = "YOUR_HF_USERNAME"  # <-- CHANGE THIS
MERGED_MODEL_ID = f"{HF_USERNAME}/Qwen2-VL-2B-ChartQA"
LORA_ADAPTER_ID = f"{HF_USERNAME}/Qwen2-VL-2B-ChartQA-LoRA"
BASE_MODEL_ID = "Qwen/Qwen2-VL-2B-Instruct"

# System prompt (must match training)
SYSTEM_PROMPT = (
    "You are a chart analysis assistant. Given a chart image and a question about it, "
    "provide a concise and accurate answer. Answer with just the value, label, or "
    "yes/no as appropriate. Do not write full sentences unless necessary."
)


def load_merged_model(use_4bit: bool = True):
    """Load the full merged model from Hugging Face.

    Args:
        use_4bit: If True, load in 4-bit quantization (saves VRAM).
                  If False, load in FP16 (better quality).

    Returns:
        Tuple of (model, processor)
    """
    print(f"Loading merged model from {MERGED_MODEL_ID}...")

    kwargs = {
        "device_map": "auto",
    }

    if use_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    else:
        kwargs["torch_dtype"] = torch.float16

    model = Qwen2VLForConditionalGeneration.from_pretrained(MERGED_MODEL_ID, **kwargs)
    processor = Qwen2VLProcessor.from_pretrained(MERGED_MODEL_ID)

    print("Model loaded successfully.")
    return model, processor


def load_adapter_model(use_4bit: bool = False):
    """Load the base model + LoRA adapters, then merge them.

    This demonstrates the full adapter workflow:
    1. Load base model
    2. Load LoRA adapters from HuggingFace
    3. Merge adapters into base model
    4. Return the merged model

    Args:
        use_4bit: If True, load base model in 4-bit (note: merging works
                  best with FP16 base model).

    Returns:
        Tuple of (model, processor)
    """
    from peft import PeftModel

    print(f"Loading base model from {BASE_MODEL_ID}...")
    base_model = Qwen2VLForConditionalGeneration.from_pretrained(
        BASE_MODEL_ID,
        torch_dtype=torch.float16,
        device_map="auto",
    )

    print(f"Loading LoRA adapters from {LORA_ADAPTER_ID}...")
    model = PeftModel.from_pretrained(base_model, LORA_ADAPTER_ID)

    print("Merging adapters into base model...")
    model = model.merge_and_unload()

    processor = Qwen2VLProcessor.from_pretrained(BASE_MODEL_ID)

    print("Model with merged adapters ready.")
    return model, processor


def ask_chart(
    model,
    processor,
    image: Image.Image,
    question: str,
    max_new_tokens: int = 128,
) -> str:
    """Ask a question about a chart image.

    Args:
        model: Loaded Qwen2-VL model
        processor: Qwen2-VL processor
        image: PIL Image of the chart
        question: Natural language question about the chart
        max_new_tokens: Maximum tokens to generate

    Returns:
        The model's answer as a string
    """
    messages = [
        {
            "role": "system",
            "content": [{"type": "text", "text": SYSTEM_PROMPT}],
        },
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": question},
            ],
        },
    ]

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(
        text=[text],
        images=[image],
        return_tensors="pt",
        padding=True,
    ).to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )

    generated_ids = output_ids[:, inputs["input_ids"].shape[1] :]
    answer = processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
    return answer


def main():
    parser = argparse.ArgumentParser(
        description="Run inference with Qwen2-VL-2B fine-tuned on ChartQA"
    )
    parser.add_argument(
        "--image",
        type=str,
        help="Path to a chart image file",
    )
    parser.add_argument(
        "--question",
        type=str,
        help="Question about the chart",
    )
    parser.add_argument(
        "--example-index",
        type=int,
        default=None,
        help="Use a ChartQA test example by index (downloads dataset)",
    )
    parser.add_argument(
        "--use-adapters",
        action="store_true",
        help="Load base model + LoRA adapters instead of merged model",
    )
    parser.add_argument(
        "--fp16",
        action="store_true",
        help="Load in FP16 instead of 4-bit (uses more VRAM, slightly better quality)",
    )
    args = parser.parse_args()

    # Validate arguments
    if args.image is None and args.example_index is None:
        parser.error("Provide either --image or --example-index")
    if args.image is not None and args.question is None:
        parser.error("--question is required when using --image")

    # Load model
    if args.use_adapters:
        model, processor = load_adapter_model()
    else:
        model, processor = load_merged_model(use_4bit=not args.fp16)

    # Get image and question
    if args.example_index is not None:
        from datasets import load_dataset

        print(f"\nLoading ChartQA test example {args.example_index}...")
        ds = load_dataset("HuggingFaceM4/ChartQA", split="test")
        example = ds[args.example_index]
        image = example["image"]
        question = args.question or example["query"]
        ground_truth = ", ".join(example["label"])
        print(f"Ground truth: {ground_truth}")
    else:
        image = Image.open(args.image).convert("RGB")
        question = args.question

    # Run inference
    print(f"\nQuestion: {question}")
    answer = ask_chart(model, processor, image, question)
    print(f"Answer:   {answer}")


if __name__ == "__main__":
    main()
