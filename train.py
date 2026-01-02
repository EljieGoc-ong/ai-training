#!/usr/bin/env python
"""
Lightweight Hugging Face fine-tuning script inspired by
https://medium.com/@myequation/why-train-from-scratch-just-fine-tune-llms-using-hugging-face-instead-06208ffad7f2.

It uses a base chat model, formats instruction data, and fine-tunes with LoRA
(optionally 4-bit/QLoRA) using the HF Trainer API.
"""

import argparse
import logging
import os
from typing import Dict, Optional, Tuple

import torch
from datasets import Dataset, DatasetDict, load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
    set_seed,
)

try:
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
except ImportError as exc:
    raise SystemExit(
        "peft is required. Install dependencies with `pip install -r requirements.txt`."
    ) from exc


LOG = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="HF LoRA fine-tuning")

    # Data
    parser.add_argument(
        "--dataset_name",
        type=str,
        default="tatsu-lab/alpaca",
        help="HF dataset repo or local path. Must expose instruction-style fields.",
    )
    parser.add_argument(
        "--dataset_split",
        type=str,
        default="train",
        help="Split name to use for training.",
    )
    parser.add_argument(
        "--eval_dataset_split",
        type=str,
        default=None,
        help="Optional split for evaluation (defaults to a train/validation split).",
    )
    parser.add_argument(
        "--validation_size",
        type=float,
        default=0.02,
        help="If no eval split is provided, take this fraction of train as validation.",
    )
    parser.add_argument(
        "--instruction_field",
        type=str,
        default="instruction",
        help="Column name containing the instruction.",
    )
    parser.add_argument(
        "--input_field",
        type=str,
        default="input",
        help="Column name containing optional additional context/input.",
    )
    parser.add_argument(
        "--output_field",
        type=str,
        default="output",
        help="Column name containing the response/target text.",
    )
    parser.add_argument(
        "--max_train_samples",
        type=int,
        default=None,
        help="Limit training examples for quick experiments.",
    )
    parser.add_argument(
        "--max_eval_samples",
        type=int,
        default=None,
        help="Limit eval examples for quick experiments.",
    )

    # Model / training
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        default="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        help="Base causal LM to fine-tune.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs/adapter",
        help="Where to store the fine-tuned adapter (and tokenizer).",
    )
    parser.add_argument(
        "--num_train_epochs",
        type=float,
        default=1.0,
        help="Number of training epochs.",
    )
    parser.add_argument(
        "--per_device_train_batch_size",
        type=int,
        default=2,
        help="Per-device batch size.",
    )
    parser.add_argument(
        "--per_device_eval_batch_size",
        type=int,
        default=2,
        help="Per-device eval batch size.",
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=8,
        help="Number of update steps to accumulate before a backward pass.",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=2e-4,
        help="Peak learning rate.",
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=0.0,
        help="Weight decay.",
    )
    parser.add_argument(
        "--warmup_ratio",
        type=float,
        default=0.03,
        help="Warmup proportion of total steps.",
    )
    parser.add_argument(
        "--lr_scheduler_type",
        type=str,
        default="cosine",
        help="Scheduler type for transformers.TrainingArguments.",
    )
    parser.add_argument(
        "--max_seq_length",
        type=int,
        default=1024,
        help="Max sequence length after tokenization.",
    )
    parser.add_argument(
        "--logging_steps",
        type=int,
        default=10,
        help="Logging frequency (in steps).",
    )
    parser.add_argument(
        "--save_steps",
        type=int,
        default=200,
        help="Checkpoint save frequency (in steps).",
    )
    parser.add_argument(
        "--eval_steps",
        type=int,
        default=200,
        help="Eval frequency (in steps).",
    )
    parser.add_argument(
        "--max_grad_norm",
        type=float,
        default=1.0,
        help="Gradient clipping norm.",
    )
    parser.add_argument(
        "--gradient_checkpointing",
        action="store_true",
        help="Enable gradient checkpointing to reduce memory footprint.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed.",
    )
    parser.add_argument(
        "--fp16",
        action="store_true",
        help="Train in float16 (disabled by default).",
    )
    parser.add_argument(
        "--bf16",
        action="store_true",
        help="Train in bfloat16 (if supported).",
    )

    # LoRA / quantization
    parser.add_argument(
        "--use_lora",
        action="store_true",
        help="Apply LoRA adapters during training.",
    )
    parser.add_argument(
        "--use_4bit",
        action="store_true",
        help="Enable 4-bit quantization (QLoRA-style).",
    )
    parser.add_argument(
        "--lora_r",
        type=int,
        default=32,
        help="LoRA rank.",
    )
    parser.add_argument(
        "--lora_alpha",
        type=int,
        default=16,
        help="LoRA alpha scaling.",
    )
    parser.add_argument(
        "--lora_dropout",
        type=float,
        default=0.05,
        help="LoRA dropout.",
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help="Optional checkpoint to resume from.",
    )
    parser.add_argument(
        "--trust_remote_code",
        action="store_true",
        help="Allow custom code from model repo (required for some architectures).",
    )

    args = parser.parse_args()

    if args.bf16 and args.fp16:
        raise ValueError("Choose at most one of bf16 or fp16.")
    if args.use_4bit and os.name == "nt":
        raise SystemExit("bitsandbytes 4-bit is not supported on Windows; use WSL/Linux.")
    return args


def build_prompt(instruction: str, user_input: Optional[str], output: Optional[str]) -> str:
    """Format a single instruction example into a chat-style prompt."""
    instruction = instruction.strip()
    user_input = (user_input or "").strip()
    output = (output or "").strip()

    prompt = f"### Instruction:\n{instruction}\n\n"
    if user_input:
        prompt += f"### Input:\n{user_input}\n\n"
    prompt += "### Response:\n"
    if output:
        prompt += output
    return prompt


def load_tokenizer(model_name: str, trust_remote_code: bool) -> AutoTokenizer:
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True, trust_remote_code=trust_remote_code)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def maybe_get_bnb_config(use_4bit: bool) -> Optional[BitsAndBytesConfig]:
    if not use_4bit:
        return None
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )


def load_model(args: argparse.Namespace, tokenizer: AutoTokenizer) -> AutoModelForCausalLM:
    dtype = None
    if args.bf16:
        dtype = torch.bfloat16
    elif args.fp16 or args.use_4bit:
        dtype = torch.float16

    quantization_config = maybe_get_bnb_config(args.use_4bit)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        device_map="auto",
        quantization_config=quantization_config,
        torch_dtype=dtype,
        trust_remote_code=args.trust_remote_code,
    )

    # Expand embeddings if tokenizer grew (rare but helps when pad_token added).
    model.resize_token_embeddings(len(tokenizer))

    if args.use_lora:
        if args.use_4bit:
            model = prepare_model_for_kbit_training(model)
        lora_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()

    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

    return model


def split_dataset(
    ds: DatasetDict,
    train_split: str,
    eval_split: Optional[str],
    validation_size: float,
    seed: int,
) -> Tuple[Dataset, Dataset]:
    if train_split not in ds:
        raise ValueError(f"Train split '{train_split}' not found in dataset {list(ds.keys())}.")

    train_ds = ds[train_split]

    if eval_split and eval_split in ds:
        eval_ds = ds[eval_split]
    else:
        split = train_ds.train_test_split(test_size=validation_size, seed=seed, shuffle=True)
        train_ds, eval_ds = split["train"], split["test"]
    return train_ds, eval_ds


def tokenize_datasets(
    train_ds: Dataset,
    eval_ds: Dataset,
    tokenizer: AutoTokenizer,
    args: argparse.Namespace,
) -> Tuple[Dataset, Dataset]:
    required_cols = {args.instruction_field, args.output_field}
    missing = required_cols - set(train_ds.column_names)
    if missing:
        raise ValueError(f"Dataset missing required columns: {missing}")

    def _tokenize(example: Dict) -> Dict:
        prompt = build_prompt(
            example[args.instruction_field],
            example.get(args.input_field, ""),
            example.get(args.output_field, ""),
        )
        encoded = tokenizer(
            prompt + tokenizer.eos_token,
            truncation=True,
            max_length=args.max_seq_length,
            padding=False,
        )
        return {"input_ids": encoded["input_ids"], "attention_mask": encoded["attention_mask"]}

    remove_cols = list(set(train_ds.column_names))
    train_tok = train_ds.map(_tokenize, remove_columns=remove_cols, desc="Tokenizing train")
    eval_tok = eval_ds.map(_tokenize, remove_columns=remove_cols, desc="Tokenizing eval")
    return train_tok, eval_tok


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    LOG.info("Args: %s", args)

    set_seed(args.seed)

    LOG.info("Loading dataset: %s", args.dataset_name)
    dataset_dict = load_dataset(args.dataset_name)
    train_ds, eval_ds = split_dataset(dataset_dict, args.dataset_split, args.eval_dataset_split, args.validation_size, args.seed)

    if args.max_train_samples:
        train_ds = train_ds.select(range(min(args.max_train_samples, len(train_ds))))
    if args.max_eval_samples:
        eval_ds = eval_ds.select(range(min(args.max_eval_samples, len(eval_ds))))

    tokenizer = load_tokenizer(args.model_name_or_path, args.trust_remote_code)
    train_tok, eval_tok = tokenize_datasets(train_ds, eval_ds, tokenizer, args)

    model = load_model(args, tokenizer)
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type=args.lr_scheduler_type,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        eval_steps=args.eval_steps,
        # evaluation_strategy="steps",
        save_total_limit=2,
        bf16=args.bf16,
        fp16=args.fp16 or args.use_4bit,
        max_grad_norm=args.max_grad_norm,
        gradient_checkpointing=args.gradient_checkpointing,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_tok,
        eval_dataset=eval_tok,
        data_collator=data_collator,
    )

    LOG.info("Starting training...")
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    LOG.info("Training completed, saving adapter to %s", args.output_dir)
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    LOG.info("Done.")


if __name__ == "__main__":
    main()


