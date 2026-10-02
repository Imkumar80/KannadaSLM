"""Unified continual-pretraining runner for KannadaSLM.

Loads hyperparameters from a YAML config or CLI overrides and runs
causal language model CPT using HuggingFace Trainer.

Usage:
    python scripts/cpt/train_cpt.py --config configs/lumma_cpt.yaml
    python scripts/cpt/train_cpt.py --config configs/qwen_cpt.yaml
    python scripts/cpt/train_cpt.py --config configs/lumma_cpt.yaml --learning-rate 3e-5
"""

import argparse
import json
import time
from pathlib import Path

import torch
import yaml
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def load_config(config_path):
    """Load YAML config and return a flat dict."""
    with open(config_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    cfg = {}
    # Flatten nested keys
    for section in raw.values():
        if isinstance(section, dict):
            cfg.update(section)
        else:
            pass  # top-level scalars handled by argparse
    return cfg


def parse_args():
    parser = argparse.ArgumentParser(description="Unified Kannada CPT runner")
    parser.add_argument("--config", required=True, help="Path to YAML config file")

    # CLI overrides (take precedence over config)
    parser.add_argument("--name", help="Model name or HF path")
    parser.add_argument("--train-file", help="Training data JSONL")
    parser.add_argument("--validation-file", help="Validation data JSONL")
    parser.add_argument("--output-dir", help="Checkpoint output directory")
    parser.add_argument("--max-length", type=int, help="Max sequence length for packing")
    parser.add_argument("--num-train-epochs", type=float)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--per-device-train-batch-size", type=int)
    parser.add_argument("--gradient-accumulation-steps", type=int)
    parser.add_argument("--logging-steps", type=int)
    parser.add_argument("--save-steps", type=int)
    parser.add_argument("--eval-steps", type=int)

    return parser.parse_args()


def resolve_path(path_str):
    """Resolve a path relative to PROJECT_ROOT if not absolute."""
    p = Path(path_str)
    if p.is_absolute():
        return p
    return PROJECT_ROOT / p


def tokenize_and_pack(dataset, tokenizer, max_length, add_special_tokens=False):
    """Tokenize and pack texts into fixed-length chunks for CLM training."""
    
    model_max_context = getattr(tokenizer, "model_max_length", 12288)
    if model_max_context > 100000:
        model_max_context = 12288

    def tokenize(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=model_max_context,
            add_special_tokens=add_special_tokens,
        )

    tokenized = dataset.map(
        tokenize, batched=True, remove_columns=dataset.column_names
    )

    def group_texts(batch):
        concatenated = {key: sum(batch[key], []) for key in batch}
        total_length = len(concatenated["input_ids"])
        # Drop the remainder that doesn't fill a full chunk
        total_length = (total_length // max_length) * max_length
        return {
            key: [
                values[i : i + max_length]
                for i in range(0, total_length, max_length)
            ]
            for key, values in concatenated.items()
        }

    return tokenized.map(group_texts, batched=True)


def main():
    args = parse_args()

    # --- Load config ---
    config_path = resolve_path(args.config)
    cfg = load_config(config_path)

    # CLI overrides
    for key in [
        "name", "train_file", "validation_file", "output_dir", "max_length",
        "num_train_epochs", "learning_rate", "per_device_train_batch_size",
        "gradient_accumulation_steps", "logging_steps", "save_steps", "eval_steps",
    ]:
        cli_val = getattr(args, key.replace("-", "_"), None)
        if cli_val is not None:
            cfg[key] = cli_val

    # --- Resolve paths ---
    model_name = cfg["name"]
    trust_remote_code = cfg.get("trust_remote_code", False)
    train_path = resolve_path(cfg["train_file"])
    val_path = resolve_path(cfg["validation_file"])
    output_dir = resolve_path(cfg["output_dir"])
    max_length = cfg.get("max_length", 1024)

    print(f"{'=' * 60}")
    print(f"KannadaSLM — Continual Pretraining")
    print(f"{'=' * 60}")
    print(f"Model:           {model_name}")
    print(f"Trust remote:    {trust_remote_code}")
    print(f"Train file:      {train_path}")
    print(f"Validation file: {val_path}")
    print(f"Output dir:      {output_dir}")
    print(f"Max length:      {max_length}")
    print(f"Config:          {config_path}")
    print(f"{'=' * 60}")

    if not train_path.exists():
        raise FileNotFoundError(f"Training data not found: {train_path}")
    if not val_path.exists():
        raise FileNotFoundError(f"Validation data not found: {val_path}")

    # --- Tokenizer ---
    tokenizer = AutoTokenizer.from_pretrained(
        model_name, trust_remote_code=trust_remote_code
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # --- Data ---
    raw = load_dataset(
        "json",
        data_files={
            "train": str(train_path),
            "validation": str(val_path),
        },
    )

    add_special_tokens = cfg.get("add_special_tokens", False)
    datasets = {
        split: tokenize_and_pack(raw[split], tokenizer, max_length, add_special_tokens)
        for split in ("train", "validation")
    }

    for split, ds in datasets.items():
        print(f"  {split}: {len(ds)} packed chunks of {max_length} tokens")

    # --- Model ---
    dtype_str = cfg.get("torch_dtype", "bfloat16")
    dtype = getattr(torch, dtype_str, torch.bfloat16)

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        trust_remote_code=trust_remote_code,
    )

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {trainable:,} trainable / {total:,} total")

    # --- Training arguments ---
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=cfg.get("num_train_epochs", 1.0),
        learning_rate=cfg.get("learning_rate", 2e-5),
        lr_scheduler_type=cfg.get("lr_scheduler_type", "cosine"),
        warmup_steps=cfg.get("warmup_steps", 60),
        per_device_train_batch_size=cfg.get("per_device_train_batch_size", 1),
        per_device_eval_batch_size=cfg.get("per_device_eval_batch_size", 1),
        gradient_accumulation_steps=cfg.get("gradient_accumulation_steps", 8),
        weight_decay=cfg.get("weight_decay", 0.01),
        logging_steps=cfg.get("logging_steps", 10),
        save_steps=cfg.get("save_steps", 200),
        eval_strategy="steps",
        eval_steps=cfg.get("eval_steps", 200),
        save_total_limit=cfg.get("save_total_limit", 2),
        bf16=cfg.get("bf16", True),
        report_to=cfg.get("report_to", "none"),
        remove_unused_columns=False,
    )

    # --- Train ---
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=datasets["train"],
        eval_dataset=datasets["validation"],
        data_collator=DataCollatorForLanguageModeling(
            tokenizer=tokenizer, mlm=False
        ),
    )

    start_time = time.time()
    trainer.train()
    elapsed = time.time() - start_time

    # --- Save ---
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    # --- Final evaluation ---
    metrics = trainer.evaluate()
    metrics["total_training_time_seconds"] = elapsed
    metrics["model"] = model_name
    metrics["config"] = str(config_path)

    print(f"\nValidation metrics: {json.dumps(metrics, indent=2)}")

    # Save training summary
    summary_path = output_dir / "training_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(f"Training summary saved to {summary_path}")


if __name__ == "__main__":
    main()
