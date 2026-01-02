# Hugging Face LoRA Fine-Tuning (Medium article recreation)

This repository recreates the training process described in the Medium post
“Why train from scratch? Just fine-tune LLMs using Hugging Face instead.” It
fine-tunes a base chat model on instruction data with LoRA (optionally
QLoRA/4-bit) using the Hugging Face `Trainer`.

## What’s included
- `train.py`: end-to-end fine-tuning script (dataset loading, prompt formatting,
  LoRA/QLoRA setup, training, checkpoint saving).
- `requirements.txt`: python dependencies (install PyTorch separately for your
  CUDA/CPU setup).

## Prerequisites
- Python 3.9+ and a GPU with enough memory for your chosen base model.
- PyTorch built for your hardware (CUDA/cuDNN, ROCm, or CPU).
- On Windows, 4-bit quantization via bitsandbytes is not supported; use WSL or
  a Linux environment for QLoRA.

## Setup
```bash
python -m venv .venv
source .venv/bin/activate           # on Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
# install torch matching your hardware, e.g.:
# pip install torch --index-url https://download.pytorch.org/whl/cu121
```

## Run a small sanity run (TinyLlama + LoRA)
```bash
python train.py \
  --model_name_or_path TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
  --dataset_name tatsu-lab/alpaca \
  --use_lora \
  --num_train_epochs 0.5 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --max_train_samples 500 \
  --output_dir outputs/tinyllama-alpaca-lora
```

## QLoRA run (mirrors the article’s efficiency focus)
```bash
python train.py \
  --model_name_or_path mistralai/Mistral-7B-Instruct-v0.2 \
  --dataset_name tatsu-lab/alpaca \
  --use_lora --use_4bit \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 16 \
  --num_train_epochs 1 \
  --max_seq_length 1024 \
  --learning_rate 2e-4 \
  --output_dir outputs/mistral-alpaca-qlora
```
(Run this in WSL/Linux with a CUDA GPU; adjust batch/grad-accumulation to fit
memory.)

## Data format
The defaults expect Alpaca-style columns:
- `instruction`: the task instruction.
- `input`: optional extra context (may be empty).
- `output`: desired response.

For other datasets, point to them with `--dataset_name` and override column
names via `--instruction_field`, `--input_field`, `--output_field`.

## How this matches the article’s process
- Start from a good base chat model instead of training from scratch.
- (Optional) Quantize to 4-bit and prepare for k-bit training to lower memory.
- Apply LoRA adapters to keep most weights frozen and train only small rank
  matrices.
- Format instruction data into `Instruction/Input/Response` prompts and train
  with the HF `Trainer`.
- Save the adapter (and tokenizer) so you can reuse or merge later.

## Quick inference with the trained adapter
```python
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from peft import PeftModel

base = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"          # same base used for training
adapter_dir = "outputs/tinyllama-alpaca-lora"       # your saved adapter path

tokenizer = AutoTokenizer.from_pretrained(adapter_dir)
base_model = AutoModelForCausalLM.from_pretrained(base, device_map="auto")
model = PeftModel.from_pretrained(base_model, adapter_dir)

generator = pipeline("text-generation", model=model, tokenizer=tokenizer, device_map="auto")
prompt = "### Instruction:\nExplain LoRA in two sentences.\n\n### Response:\n"
print(generator(prompt, max_new_tokens=128, do_sample=True, temperature=0.8)[0]["generated_text"])
```

## Tips
- Use `--max_train_samples`/`--max_eval_samples` for quick dry runs.
- Increase `gradient_accumulation_steps` instead of batch size if GPU memory is
  tight.
- Set `--gradient_checkpointing` for larger models to save memory (slower).


