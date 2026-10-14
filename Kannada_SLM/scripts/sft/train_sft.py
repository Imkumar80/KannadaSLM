"""
scripts/sft/train_sft.py

Lightweight SFT entrypoint for the M1-100M checkpoint, using the token-ID-safe
ChatMLDataCollator (see collator.py) instead of TRL's
DataCollatorForCompletionOnlyLM.

Run (PowerShell):
    & "C:\\Users\\ug-ise\\anaconda3\\envs\\KannadaSLM\\python.exe" scripts/sft/train_sft.py
"""

from __future__ import annotations

import argparse
import logging
import sys
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')

from pathlib import Path

import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
)

from collator import ChatMLDataCollator, sanity_check

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", type=str, default="checkpoints/lumma_100m_cpt/final")
    p.add_argument("--data-dir", type=str, default="data/sft")
    p.add_argument("--output-dir", type=str, default="checkpoints/lumma_100m_sft")
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--per-device-train-batch-size", type=int, default=4)
    p.add_argument("--per-device-eval-batch-size", type=int, default=4)
    p.add_argument("--gradient-accumulation-steps", type=int, default=4) # Effective BS 16
    p.add_argument("--learning-rate", type=float, default=2.5e-5)
    p.add_argument("--num-train-epochs", type=float, default=3.0)
    p.add_argument("--eval-steps", type=int, default=200)
    p.add_argument("--save-steps", type=int, default=200)
    p.add_argument("--logging-steps", type=int, default=10)
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gradient-checkpointing", action="store_true")
    p.add_argument(
        "--strict-masking",
        action="store_true",
        default=True,
        help="Raise if any example yields zero trainable (unmasked) tokens.",
    )
    p.add_argument(
        "--skip-sanity-check",
        action="store_true",
        help="Skip the pre-flight decode-and-print masking check.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    logger.info("Loading tokenizer/model from %s", args.model_path)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    
    # Initialize <|im_start|> and <|im_end|> if not in tokenizer
    chat_tokens = ["<|im_start|>", "<|im_end|>"]
    tokenizer.add_special_tokens({'additional_special_tokens': chat_tokens})

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.float32,
        trust_remote_code=True,
        device_map="auto"
    )
    model.resize_token_embeddings(len(tokenizer))

    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False  # required alongside grad checkpointing

    logger.info("Loading datasets from directory: %s", args.data_dir)
    data_dir = Path(args.data_dir)
    train_files = list(data_dir.glob("train_*.jsonl"))
    val_files = list(data_dir.glob("val_*.jsonl"))
    
    if not train_files:
        raise ValueError(f"No train_*.jsonl files found in {data_dir}. Run the data generation scripts first!")

    data_files = {"train": [str(f) for f in train_files]}
    if val_files:
        data_files["validation"] = [str(f) for f in val_files]

    raw_datasets = load_dataset(
        "json",
        data_files=data_files,
    )
    has_val = "validation" in raw_datasets

    collator = ChatMLDataCollator(
        tokenizer=tokenizer,
        max_length=args.max_length,
        strict=args.strict_masking,
    )

    # --- Pre-flight sanity check -------------------------------------------------
    if not args.skip_sanity_check:
        example = raw_datasets["train"][0]
        logger.info("Running pre-flight masking sanity check on train[0]...")
        sanity_check(collator, example["messages"])

    # --- TrainingArguments: the version-sensitive bits, set explicitly ----------
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        num_train_epochs=args.num_train_epochs,
        logging_steps=args.logging_steps,
        eval_strategy="epoch" if has_val else "no",  
        save_strategy="epoch",
        save_total_limit=3,
        load_best_model_at_end=has_val,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(),
        report_to=["none"],
        remove_unused_columns=False,  # DO NOT REMOVE THIS
        label_names=["labels"],
        seed=args.seed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=raw_datasets["train"],
        eval_dataset=raw_datasets["validation"] if "validation" in raw_datasets else None,
        data_collator=collator,
    )

    logger.info("Starting training...")
    trainer.train()

    final_output = Path(args.output_dir) / "final"
    logger.info("Saving final model to %s", final_output)
    trainer.save_model(str(final_output))
    tokenizer.save_pretrained(str(final_output))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logger.exception("Training failed.")
        sys.exit(1)
