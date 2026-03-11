"""
Standalone inference script for SmolVLM-Instruct fine-tuned on ChartQA.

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
    pip install transformers>=4.46.0 accelerate peft bitsandbytes pillow datasets
"""

import argparse
import torch
from PIL import Image
from transformers import AutoModelForVision2Seq, AutoProcessor, BitsAndBytesConfig


# ============================================================
# CONFIGURATION
# ============================================================
HF_USERNAME = "YOUR_HF_USERNAME"  # <-- CHANGE THIS

MERGED_MODEL_ID = f"{HF_USERNAME}/SmolVLM-ChartQA"
LORA_ADAPTER_ID = f"{HF_USERNAME}/SmolVLM-ChartQA-LoRA"
BASE_MODEL_ID = "HuggingFaceTB/SmolVLM-Instruct"

# Instruction prefix (must match training)
INSTRUCTION = (
    "Look at this chart image and answer the following question with a short, "
    "concise answer (a number, label, or yes/no). "
)


def load_merged_model(use_4bit: bool = True):
    """Load the full merged model from Hugging Face.

    Args:
        use_4bit: If True, load in 4-bit quantization (~2 GB VRAM).
                  If False, load in FP16 (~4.5 GB VRAM).
    """
    print(f"Loading merged model from {MERGED_MODEL_ID}...")

    kwargs = {"device_map": "auto"}
    if use_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    else:
        kwargs["torch_dtype"] = torch.float16

    model = AutoModelForVision2Seq.from_pretrained(MERGED_MODEL_ID, **kwargs)
    processor = AutoProcessor.from_pretrained(MERGED_MODEL_ID)
    processor.image_processor.do_image_splitting = False

    print("Model loaded.")
    return model, processor


def load_adapter_model():
    """Load base model + LoRA adapters, merge, and return.

    Demonstrates the full adapter workflow:
    1. Load base SmolVLM-Instruct in FP16
    2. Load LoRA adapters from HuggingFace
    3. Merge adapters into base model
    """
    from peft import PeftModel

    print(f"Loading base model from {BASE_MODEL_ID}...")
    base_model = AutoModelForVision2Seq.from_pretrained(
        BASE_MODEL_ID, torch_dtype=torch.float16, device_map="auto",
    )

    print(f"Loading LoRA adapters from {LORA_ADAPTER_ID}...")
    model = PeftModel.from_pretrained(base_model, LORA_ADAPTER_ID)

    print("Merging adapters into base model...")
    model = model.merge_and_unload()

    processor = AutoProcessor.from_pretrained(BASE_MODEL_ID)
    processor.image_processor.do_image_splitting = False

    print("Model with merged adapters ready.")
    return model, processor


def ask_chart(model, processor, image: Image.Image, question: str, max_new_tokens: int = 128) -> str:
    """Ask a question about a chart image."""
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": INSTRUCTION + question},
            ],
        },
    ]

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors="pt", padding=True).to(model.device)

    with torch.no_grad():
        output_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)

    generated_ids = output_ids[:, inputs["input_ids"].shape[1]:]
    return processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()


def main():
    parser = argparse.ArgumentParser(description="Run inference with SmolVLM fine-tuned on ChartQA")
    parser.add_argument("--image", type=str, help="Path to a chart image file")
    parser.add_argument("--question", type=str, help="Question about the chart")
    parser.add_argument("--example-index", type=int, default=None, help="Use a ChartQA test example by index")
    parser.add_argument("--use-adapters", action="store_true", help="Use LoRA adapters instead of merged model")
    parser.add_argument("--fp16", action="store_true", help="Load in FP16 instead of 4-bit")
    args = parser.parse_args()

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
        print(f"Ground truth: {', '.join(example['label'])}")
    else:
        image = Image.open(args.image).convert("RGB")
        question = args.question

    # Run inference
    print(f"\nQuestion: {question}")
    answer = ask_chart(model, processor, image, question)
    print(f"Answer:   {answer}")


if __name__ == "__main__":
    main()
