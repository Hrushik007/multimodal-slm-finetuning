# SmolVLM Fine-Tuned on ChartQA

Multimodal fine-tuning of [SmolVLM-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-Instruct) (2.2B) on the [ChartQA](https://huggingface.co/datasets/HuggingFaceM4/ChartQA) dataset using QLoRA. The model answers natural language questions about chart and graph images.

## Table of Contents

- [Overview](#overview)
- [Quick Start](#quick-start)
- [Project Structure](#project-structure)
- [Design Decisions](#design-decisions)
- [Training Details](#training-details)
- [Inference Guide](#inference-guide)
- [Running on Kaggle](#running-on-kaggle)
- [Hugging Face Model](#hugging-face-model)
- [Requirements](#requirements)

## Overview

This project fine-tunes a Small Language Model (SLM) for chart question answering. Given a chart image and a question, the model produces a concise answer (a value, label, or yes/no).

**Key Highlights:**
- **Model**: SmolVLM-Instruct (2.2B parameters) — fixed image resolution, no OOM surprises
- **Method**: QLoRA (4-bit quantization + LoRA adapters)
- **Dataset**: ChartQA — 28,299 training examples of chart images with Q&A pairs
- **Hardware**: Runs entirely on a single NVIDIA T4 GPU (16GB VRAM)
- **Deliverables**: Both LoRA adapters and a full merged model on Hugging Face

## Quick Start

### Install Dependencies

```bash
pip install transformers>=4.46.0 accelerate peft bitsandbytes pillow datasets
```

### Run Inference (Full Merged Model)

```python
import torch
from transformers import AutoModelForVision2Seq, AutoProcessor, BitsAndBytesConfig
from PIL import Image

MODEL_ID = "YOUR_HF_USERNAME/SmolVLM-ChartQA"  # <-- Change this

# Load model in 4-bit for low memory usage (~2 GB VRAM)
model = AutoModelForVision2Seq.from_pretrained(
    MODEL_ID,
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    ),
    device_map="auto",
)
processor = AutoProcessor.from_pretrained(MODEL_ID)
processor.image_processor.do_image_splitting = False  # Must match training

# Prepare input
image = Image.open("your_chart.png").convert("RGB")
question = "What is the highest value shown in this chart?"

INSTRUCTION = (
    "Look at this chart image and answer the following question with a short, "
    "concise answer (a number, label, or yes/no). "
)

messages = [
    {
        "role": "user",
        "content": [
            {"type": "image"},
            {"type": "text", "text": INSTRUCTION + question}
        ]
    }
]

text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = processor(text=[text], images=[image], return_tensors="pt", padding=True).to(model.device)

# Generate answer
with torch.no_grad():
    output_ids = model.generate(**inputs, max_new_tokens=128, do_sample=False)

generated_ids = output_ids[:, inputs['input_ids'].shape[1]:]
answer = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
print(f"Answer: {answer}")
```

### Run Inference (LoRA Adapters)

```python
from transformers import AutoModelForVision2Seq, AutoProcessor
from peft import PeftModel
import torch

BASE_MODEL_ID = "HuggingFaceTB/SmolVLM-Instruct"
ADAPTER_ID = "YOUR_HF_USERNAME/SmolVLM-ChartQA-LoRA"  # <-- Change this

# Step 1: Load base model
base_model = AutoModelForVision2Seq.from_pretrained(
    BASE_MODEL_ID, torch_dtype=torch.float16, device_map="auto"
)

# Step 2: Load and merge LoRA adapters
model = PeftModel.from_pretrained(base_model, ADAPTER_ID)
model = model.merge_and_unload()

# Step 3: Load processor and run inference (same as above)
processor = AutoProcessor.from_pretrained(BASE_MODEL_ID)
processor.image_processor.do_image_splitting = False  # Must match training
# ...use ask_chart() or the code above...
```

### CLI Inference Script

```bash
# With a local image
python src/inference.py --image chart.png --question "What is the total revenue?"

# With a ChartQA test example
python src/inference.py --example-index 0

# Using LoRA adapters instead of merged model
python src/inference.py --image chart.png --question "..." --use-adapters
```

## Project Structure

```
Prime-Time/
├── README.md                    # This file
├── requirements.txt             # Python dependencies
├── MODEL_CARD.md                # Hugging Face model card template
├── notebooks/
│   ├── train.ipynb              # Full training notebook (run on Kaggle T4)
│   └── inference.ipynb          # Inference examples (3 methods)
└── src/
    └── inference.py             # Standalone CLI inference script
```

## Design Decisions

Every major decision is documented here and in the training notebook.

### Model: SmolVLM-Instruct (2.2B)

| Criteria | Why SmolVLM-Instruct |
|----------|---------------------|
| **Size** | 2.2B params — a true SLM that fits on T4 with room for batch training |
| **Image handling** | Fixed 384×384 resolution via SigLIP → predictable vision token count → no OOM |
| **Architecture** | SigLIP vision encoder + SmolLM2-1.7B language backbone + MLP connector |
| **Ecosystem** | Built by HuggingFace; first-class support for PEFT, TRL, BitsAndBytes |
| **vs Qwen2-VL** | Qwen2-VL uses dynamic image tokenization that causes OOM on T4; SmolVLM's fixed resolution avoids this entirely |

### Fine-Tuning: QLoRA (4-bit NF4 + LoRA)

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| **Quantization** | 4-bit NF4 | Reduces base model VRAM from ~5GB to ~2GB; NF4 is optimal for normally-distributed weights |
| **Double quantization** | Enabled | Quantizes the quantization constants; saves ~0.4GB extra |
| **Image splitting** | Disabled (`do_image_splitting=False`) | SmolVLM defaults to splitting images into sub-images, causing a shape mismatch with `apply_chat_template`'s fixed `<image>` token count. Disabled for deterministic token counts; charts don't need sub-image splitting |
| **LoRA rank (r)** | 64 | Higher capacity for learning chart-specific patterns on T4 |
| **LoRA alpha** | 128 (2×r) | Standard scaling convention; effective LR multiplier = alpha/r = 2 |
| **LoRA dropout** | 0.05 | Light regularization without significant information loss |
| **Target modules** | Language model linears only | Vision encoder (SigLIP) frozen — its pre-trained features already extract chart elements well; adapter training targets language decoder's answer generation |
| **Bias** | None | Standard for LoRA; biases don't benefit from adaptation |

### Training Hyperparameters

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| **Epochs** | 2 | Full 28K dataset × 2 epochs for thorough chart pattern learning |
| **Batch size** | 4 per device | Fixed image resolution means predictable memory — batch 4 fits T4 comfortably |
| **Grad accumulation** | 4 steps | Effective batch size = 16; smooth gradient estimates |
| **Learning rate** | 1e-4 | Slightly lower than standard 2e-4 for longer training (2 epochs × 28K) |
| **LR scheduler** | Cosine | Smooth decay; standard for fine-tuning |
| **Warmup** | 3% of steps | ~20 steps of ramp-up to prevent early instability |
| **Optimizer** | Paged AdamW 8-bit | 8-bit optimizer saves ~50% optimizer memory; paging prevents OOM |
| **Weight decay** | 0.01 | Mild L2 regularization |
| **Max seq length** | 512 tokens | ChartQA answers are short; 512 covers all examples with margin |
| **Precision** | BF16 | More numerically stable than FP16 |
| **Gradient checkpointing** | Enabled | Trades compute for ~40% VRAM savings |

### Dataset: ChartQA

| Property | Value |
|----------|-------|
| **Train split** | 28,299 examples (full dataset) |
| **Validation** | 1,920 examples (500 used during training) |
| **Test** | 2,500 examples |
| **Columns** | image (PIL), query (string), label (list[string]) |
| **Answer types** | Numeric values, yes/no, category labels, proper nouns |

## Training Details

### Memory Profile (T4, 16GB VRAM)

| Component | VRAM Usage |
|-----------|-----------|
| Base model (4-bit) | ~2.0 GB |
| LoRA adapters (r=64, LM only) | ~0.4 GB |
| Optimizer states (8-bit) | ~0.8 GB |
| Activations + gradients | ~5-7 GB |
| **Total** | **~9-11 GB** |

### Training Time Estimates (T4)

| Dataset Size | Approximate Time |
|-------------|-----------------|
| 28,299 samples × 2 epochs | ~16-24 hours |

## Inference Guide

See `notebooks/inference.ipynb` for detailed examples covering:

1. **Full merged model** — Load the standalone fine-tuned model directly
2. **LoRA adapters** — Load base model + adapters, merge, then infer
3. **Batch inference** — Process multiple chart images efficiently

### Memory Requirements for Inference

| Method | VRAM (4-bit) | VRAM (FP16) |
|--------|-------------|-------------|
| Merged model | ~2 GB | ~4.5 GB |
| Adapter model | ~4.5 GB (merge requires FP16) | ~4.5 GB |

## Running on Kaggle

1. Create a new Kaggle notebook
2. Go to **Settings > Accelerator** and select **GPU T4 x2**
3. Upload `notebooks/train.ipynb` or copy-paste its cells
4. Add your Hugging Face token:
   - Go to **Add-ons > Secrets**
   - Add a secret named `HF_TOKEN` with your [HuggingFace access token](https://huggingface.co/settings/tokens)
5. Update `HF_USERNAME` in the configuration cell
6. Run all cells

## Hugging Face Model

After training, two repositories are created on Hugging Face:

| Repository | Contents |
|-----------|----------|
| `YOUR_HF_USERNAME/SmolVLM-ChartQA` | Full merged model (recommended) |
| `YOUR_HF_USERNAME/SmolVLM-ChartQA-LoRA` | LoRA adapters only |

See `MODEL_CARD.md` for the Hugging Face model page README template.

## Requirements

- Python 3.9+
- NVIDIA GPU with CUDA support (T4 or better)
- ~10GB disk space

Install dependencies:

```bash
pip install -r requirements.txt
```

Or install directly:

```bash
pip install transformers>=4.46.0 accelerate peft trl bitsandbytes pillow datasets huggingface_hub
```

## License

This project fine-tunes the [SmolVLM-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-Instruct) model (Apache 2.0) on the [ChartQA](https://huggingface.co/datasets/HuggingFaceM4/ChartQA) dataset (GPL-3.0).

## Acknowledgments

- [SmolVLM](https://huggingface.co/HuggingFaceTB/SmolVLM-Instruct) by Hugging Face
- [ChartQA](https://arxiv.org/abs/2203.10244) by Ahmed Masry et al.
- [PEFT](https://github.com/huggingface/peft) and [TRL](https://github.com/huggingface/trl) by Hugging Face
- [BitsAndBytes](https://github.com/TimDettmers/bitsandbytes) by Tim Dettmers
