---
license: apache-2.0
base_model: Qwen/Qwen2-VL-2B-Instruct
datasets:
  - HuggingFaceM4/ChartQA
tags:
  - chart-qa
  - visual-question-answering
  - multimodal
  - qwen2-vl
  - qlora
  - fine-tuned
pipeline_tag: image-text-to-text
---

# Qwen2-VL-2B Fine-Tuned on ChartQA

This model is a fine-tuned version of [Qwen2-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct) trained on the [ChartQA](https://huggingface.co/datasets/HuggingFaceM4/ChartQA) dataset. It answers natural language questions about chart and graph images.

## Model Description

- **Base Model**: Qwen2-VL-2B-Instruct (2B parameters)
- **Fine-Tuning Method**: QLoRA (4-bit NF4 quantization + LoRA adapters, rank 64)
- **Dataset**: ChartQA (28,299 chart-image Q&A pairs)
- **Task**: Visual Question Answering on charts and graphs
- **Training Hardware**: NVIDIA T4 GPU (16GB VRAM)

## Quick Start

### Install Dependencies

```bash
pip install transformers accelerate peft bitsandbytes qwen-vl-utils pillow
```

### Load and Run Inference

```python
import torch
from transformers import Qwen2VLForConditionalGeneration, Qwen2VLProcessor, BitsAndBytesConfig
from PIL import Image

MODEL_ID = "YOUR_HF_USERNAME/Qwen2-VL-2B-ChartQA"  # <-- Change this

# Load model in 4-bit for efficient inference
model = Qwen2VLForConditionalGeneration.from_pretrained(
    MODEL_ID,
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    ),
    device_map="auto",
)
processor = Qwen2VLProcessor.from_pretrained(MODEL_ID)

# Prepare input
image = Image.open("your_chart.png").convert("RGB")
question = "What is the highest value shown in this chart?"

SYSTEM_PROMPT = (
    "You are a chart analysis assistant. Given a chart image and a question about it, "
    "provide a concise and accurate answer. Answer with just the value, label, or "
    "yes/no as appropriate. Do not write full sentences unless necessary."
)

messages = [
    {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
    {
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": question}
        ]
    }
]

text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = processor(text=[text], images=[image], return_tensors="pt", padding=True).to(model.device)

with torch.no_grad():
    output_ids = model.generate(**inputs, max_new_tokens=128, do_sample=False)

generated_ids = output_ids[:, inputs["input_ids"].shape[1]:]
answer = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
print(f"Answer: {answer}")
```

### Using LoRA Adapters

If you prefer to load the base model and merge adapters at runtime:

```python
from transformers import Qwen2VLForConditionalGeneration, Qwen2VLProcessor
from peft import PeftModel
import torch

BASE_MODEL_ID = "Qwen/Qwen2-VL-2B-Instruct"
ADAPTER_ID = "YOUR_HF_USERNAME/Qwen2-VL-2B-ChartQA-LoRA"  # <-- Change this

# Load base model
base_model = Qwen2VLForConditionalGeneration.from_pretrained(
    BASE_MODEL_ID, torch_dtype=torch.float16, device_map="auto"
)

# Load and merge adapters
model = PeftModel.from_pretrained(base_model, ADAPTER_ID)
model = model.merge_and_unload()  # Fuses adapter weights into base model

processor = Qwen2VLProcessor.from_pretrained(BASE_MODEL_ID)
# ...run inference as above...
```

## Training Details

### Hyperparameters

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| LoRA rank (r) | 64 | Balances expressiveness and memory for vision-language tasks |
| LoRA alpha | 128 | 2x rank scaling convention for stable training |
| LoRA dropout | 0.05 | Light regularization |
| Target modules | All linear layers | Adapts vision encoder + cross-attention + language decoder |
| Quantization | 4-bit NF4 + double quant | Fits T4 VRAM; NF4 optimal for normally-distributed weights |
| Learning rate | 2e-4 | Standard for QLoRA fine-tuning |
| Batch size | 4 (effective 8) | Max for T4; gradient accumulation of 2 for stability |
| Epochs | 1 | Sufficient for LoRA on 28K examples; avoids overfitting |
| Optimizer | Paged AdamW 8-bit | Memory-efficient optimizer with CPU paging |
| LR scheduler | Cosine with 3% warmup | Smooth decay with stabilized start |
| Max sequence length | 1024 | Covers all ChartQA examples with margin |
| Precision | BF16 | Better numerical stability than FP16 |

### Training Infrastructure

- **Hardware**: NVIDIA T4 (16GB VRAM)
- **Training time**: ~2-4 hours (5K samples) / ~10-16 hours (full dataset)
- **Peak VRAM**: ~10-12 GB
- **Library stack**: Transformers + PEFT + TRL + BitsAndBytes

### Dataset

The [ChartQA](https://huggingface.co/datasets/HuggingFaceM4/ChartQA) dataset contains chart images paired with questions and answers:

| Split | Examples |
|-------|---------|
| Train | 28,299 |
| Validation | 1,920 |
| Test | 2,500 |

Answer types include numeric values, yes/no, category labels, and proper nouns.

## Inference VRAM Requirements

| Precision | VRAM |
|-----------|------|
| 4-bit (recommended) | ~2.5 GB |
| FP16 | ~4.5 GB |

## Intended Use

This model is designed for answering questions about charts, graphs, and data visualizations. Suitable for:
- Automated chart data extraction
- Accessibility tools for visually impaired users
- Data analysis automation
- Educational tools

## Limitations

- Trained primarily on English-language charts
- Performance depends on chart image quality and resolution
- May struggle with highly complex or unconventional chart types
- Answers are typically short (values/labels); not designed for detailed explanations

## Source Code

Full training and inference code is available on GitHub: [Prime-Time](https://github.com/YOUR_USERNAME/Prime-Time)

## Citation

If you use this model, please cite the original works:

```bibtex
@inproceedings{masry2022chartqa,
  title={ChartQA: A Benchmark for Question Answering about Charts with Visual and Logical Reasoning},
  author={Masry, Ahmed and Long, Do Xuan and Tan, Jia Qing and Joty, Shafiq and Hoque, Enamul},
  booktitle={Findings of ACL},
  year={2022}
}

@article{wang2024qwen2vl,
  title={Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution},
  author={Wang, Peng and Bai, Shuai and Tan, Sinan and others},
  journal={arXiv preprint arXiv:2409.12191},
  year={2024}
}
```
