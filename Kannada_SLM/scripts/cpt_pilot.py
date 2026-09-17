"""Run causal-language-model continued pretraining.

Full-parameter CPT is the default. Use ``--use-lora`` only to reproduce the
earlier parameter-efficient pilot.
"""

import argparse
from pathlib import Path

from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B"
DEFAULT_TRAIN = PROJECT_ROOT / "data" / "cpt" / "train_1m.jsonl"
DEFAULT_VALIDATION = PROJECT_ROOT / "data" / "cpt" / "validation_1m.jsonl"
DEFAULT_OUTPUT = PROJECT_ROOT / "checkpoints" / "M1-1M"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--train-file", default=str(DEFAULT_TRAIN))
    parser.add_argument("--validation-file", default=str(DEFAULT_VALIDATION))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--num-train-epochs", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument(
        "--use-lora", action="store_true",
        help="Use LoRA instead of full-parameter CPT. Off by default."
    )
    return parser.parse_args()


def tokenize_split(dataset, tokenizer, max_length):
    def tokenize(batch):
        return tokenizer(batch["text"], truncation=False, add_special_tokens=False)

    tokenized = dataset.map(tokenize, batched=True, remove_columns=dataset.column_names)

    def group_texts(batch):
        concatenated = {key: sum(batch[key], []) for key in batch}
        total_length = len(concatenated["input_ids"])
        total_length = (total_length // max_length) * max_length
        return {
            key: [values[index : index + max_length] for index in range(0, total_length, max_length)]
            for key, values in concatenated.items()
        }

    return tokenized.map(group_texts, batched=True)


def add_lora(model):
    from peft import LoraConfig, TaskType, get_peft_model

    config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, config)
    model.print_trainable_parameters()
    return model


def main():
    args = parse_args()
    train_path = Path(args.train_file)
    validation_path = Path(args.validation_file)
    if not train_path.exists() or not validation_path.exists():
        raise FileNotFoundError(
            f"Missing pilot data. Run build_cpt_corpus.py first: {train_path}"
        )

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    raw = load_dataset(
        "json",
        data_files={"train": str(train_path), "validation": str(validation_path)},
    )
    datasets = {
        split: tokenize_split(raw[split], tokenizer, args.max_length)
        for split in ("train", "validation")
    }
    print({split: len(value) for split, value in datasets.items()})

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype="auto",
    )
    if args.use_lora:
        model = add_lora(model)
    else:
        trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
        total = sum(parameter.numel() for parameter in model.parameters())
        print(f"Full-parameter CPT: trainable params {trainable:,} / {total:,}")

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.num_train_epochs,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        eval_strategy="steps",
        eval_steps=args.save_steps,
        save_total_limit=2,
        bf16=True,
        report_to="none",
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=datasets["train"],
        eval_dataset=datasets["validation"],
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    )
    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    metrics = trainer.evaluate()
    print(f"Validation metrics: {metrics}")


if __name__ == "__main__":
    main()