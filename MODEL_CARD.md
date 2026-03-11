---
license: apache-2.0
base_model: HuggingFaceTB/SmolVLM-Instruct
datasets:
  - HuggingFaceM4/ChartQA
tags:
  - chart-qa
  - visual-question-answering
  - multimodal
  - smolvlm
  - qlora
  - fine-tuned
pipeline_tag: image-text-to-text
---

# SmolVLM Fine-Tuned on ChartQA

This model is a fine-tuned version of [SmolVLM-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-Instruct) (2.2B) trained on the [ChartQA](https://huggingface.co/datasets/HuggingFaceM4/ChartQA) dataset. It answers natural language questions about chart and graph images.

## Model Description

- **Base Model**: SmolVLM-Instruct (2.2B parameters — SigLIP vision encoder + SmolLM2-1.7B language backbone)
- **Fine-Tuning Method**: QLoRA (4-bit NF4 quantization + LoRA adapters, rank 32, language model only)
- **Dataset**: ChartQA (28,299 chart-image Q&A pairs)
- **Task**: Visual Question Answering on charts and graphs
- **Training Hardware**: NVIDIA T4 GPU (16GB VRAM)

## Quick Start

### Install Dependencies

```bash
pip install transformers>=4.46.0 accelerate peft bitsandbytes pillow
```

### Load and Run Inference

```python
import torch
from transformers import AutoModelForVision2Seq, AutoProcessor, BitsAndBytesConfig
from PIL import Image

MODEL_ID = "YOUR_HF_USERNAME/SmolVLM-ChartQA"  # <-- Change this

# Load model in 4-bit (~2 GB VRAM)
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

with torch.no_grad():
    output_ids = model.generate(**inputs, max_new_tokens=128, do_sample=False)

generated_ids = output_ids[:, inputs["input_ids"].shape[1]:]
answer = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
print(f"Answer: {answer}")
```

### Using LoRA Adapters

If you prefer to load the base model and merge adapters at runtime:

```python
from transformers import AutoModelForVision2Seq, AutoProcessor
from peft import PeftModel
import torch

BASE_MODEL_ID = "HuggingFaceTB/SmolVLM-Instruct"
ADAPTER_ID = "YOUR_HF_USERNAME/SmolVLM-ChartQA-LoRA"  # <-- Change this

# Load base model
base_model = AutoModelForVision2Seq.from_pretrained(
    BASE_MODEL_ID, torch_dtype=torch.float16, device_map="auto"
)

# Load and merge adapters
model = PeftModel.from_pretrained(base_model, ADAPTER_ID)
model = model.merge_and_unload()  # Fuses adapter weights into base model

processor = AutoProcessor.from_pretrained(BASE_MODEL_ID)
processor.image_processor.do_image_splitting = False  # Must match training
# ...run inference as above...
```

## Training Details

### Hyperparameters

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| LoRA rank (r) | 32 | Good expressiveness for chart-domain adaptation |
| LoRA alpha | 64 | 2x rank scaling convention for stable training |
| LoRA dropout | 0.05 | Light regularization |
| Target modules | Language model linears only | Vision encoder (SigLIP) frozen; pre-trained features already strong |
| Quantization | 4-bit NF4 + double quant | Fits T4 VRAM; NF4 optimal for normally-distributed weights |
| Learning rate | 2e-4 | Standard for QLoRA fine-tuning |
| Batch size | 4 (effective 16) | Fixed image tokens = predictable memory; grad accumulation of 4 |
| Epochs | 1 | Sufficient for LoRA on 28K examples; avoids overfitting |
| Optimizer | Paged AdamW 8-bit | Memory-efficient optimizer with CPU paging |
| LR scheduler | Cosine with 3% warmup | Smooth decay with stabilized start |
| Max sequence length | 512 | Covers all ChartQA examples with margin |
| Precision | BF16 | Better numerical stability than FP16 |

### Training Infrastructure

- **Hardware**: NVIDIA T4 (16GB VRAM)
- **Training time**: ~2-3 hours (5K samples) / ~8-14 hours (full dataset)
- **Peak VRAM**: ~8-10 GB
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
| 4-bit (recommended) | ~2 GB |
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

@article{allal2025smolvlm,
  title={SmolVLM: Redefining small and efficient multimodal models},
  author={Allal, Loubna Ben and others},
  journal={arXiv preprint arXiv:2504.05299},
  year={2025}
}
```
