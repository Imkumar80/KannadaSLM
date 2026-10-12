import os
import sys
import json
import argparse
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    TrainerCallback
)
from peft import LoraConfig, get_peft_model, TaskType
from svara_dataset import SvaraSpeechDataset, svara_data_collator

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

class MetricsLoggingCallback(TrainerCallback):
    def __init__(self, log_path="training_metrics.json"):
        self.log_path = log_path
        self.history = []

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs:
            entry = {
                "step": state.global_step,
                "epoch": state.epoch,
                **logs
            }
            self.history.append(entry)
            with open(self.log_path, "w", encoding="utf-8") as f:
                json.dump(self.history, f, indent=2)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_data", type=str, default="train_preprocessed.jsonl")
    parser.add_argument("--val_data", type=str, default="val_preprocessed.jsonl")
    parser.add_argument("--model_path", type=str, default="model/svara-tts-v1")
    parser.add_argument("--output_dir", type=str, default="./svara_kannada_lora")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--lora_r", type=int, default=32)
    parser.add_argument("--lora_alpha", type=int, default=64)
    parser.add_argument("--pilot", action="store_true", help="Run in pilot mode for 5 steps")
    args = parser.parse_args()

    print("=" * 60)
    print(" Kannada Svara-TTS v1 Fine-Tuning Pipeline (LoRA)")
    print("=" * 60)
    print(f"CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"GPU: {torch.cuda.get_device_name(0)} ({vram_gb:.2f} GB VRAM)")
        
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"\n1. Loading Tokenizer & Model from {args.model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        device_map=device
    )
    
    # Enable gradient checkpointing to conserve VRAM
    model.gradient_checkpointing_enable()

    print(f"\n2. Configuring LoRA (rank={args.lora_r}, alpha={args.lora_alpha})...")
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none"
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    print(f"\n3. Loading Datasets...")
    train_dataset = SvaraSpeechDataset(args.train_data, tokenizer, max_seq_len=768)
    val_dataset = SvaraSpeechDataset(args.val_data, tokenizer, max_seq_len=768) if os.path.exists(args.val_data) else None
    print(f"Train samples: {len(train_dataset)}")
    if val_dataset:
        print(f"Validation samples: {len(val_dataset)}")

    os.makedirs(args.output_dir, exist_ok=True)
    metrics_file = os.path.join(args.output_dir, "training_metrics.json")
    
    max_steps = 5 if args.pilot else -1
    eval_steps = 5 if args.pilot else 25
    save_steps = 5 if args.pilot else 25
    logging_steps = 1 if args.pilot else 5

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=10,
        num_train_epochs=1 if args.pilot else args.epochs,
        max_steps=max_steps,
        logging_steps=logging_steps,
        eval_strategy="steps" if val_dataset else "no",
        eval_steps=eval_steps if val_dataset else None,
        save_strategy="steps",
        save_steps=save_steps,
        save_total_limit=2,
        bf16=True,
        optim="adamw_torch",
        report_to="none",
        load_best_model_at_end=True if (val_dataset and not args.pilot) else False,
        metric_for_best_model="eval_loss" if (val_dataset and not args.pilot) else None,
        greater_is_better=False
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=svara_data_collator,
        callbacks=[MetricsLoggingCallback(metrics_file)]
    )

    print("\n4. Starting Training...")
    train_result = trainer.train()
    print("Training Complete!")
    print(f"Global steps: {train_result.global_step}, Train Loss: {train_result.training_loss:.4f}")

    print(f"\n5. Saving Best Adapter & Config to {args.output_dir}...")
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    # Save summary report
    summary = {
        "global_step": train_result.global_step,
        "train_loss": round(train_result.training_loss, 4),
        "pilot_mode": args.pilot,
        "epochs": args.epochs,
        "learning_rate": args.lr,
        "batch_size": args.batch_size * args.grad_accum,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "train_samples": len(train_dataset),
        "val_samples": len(val_dataset) if val_dataset else 0
    }
    with open(os.path.join(args.output_dir, "train_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
        
    print(f"Summary written to {os.path.join(args.output_dir, 'train_summary.json')}")

if __name__ == "__main__":
    main()
