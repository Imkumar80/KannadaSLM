"""Evaluate Base Qwen against a full-CPT checkpoint or LoRA adapter."""

import argparse
import gc
import json
import math
import re
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from baseline import TEST_BATTERY


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B"
DEFAULT_ADAPTER = PROJECT_ROOT / "checkpoints" / "M1-cpt-100k"
DEFAULT_VALIDATION = PROJECT_ROOT / "data" / "cpt" / "validation_100k.jsonl"
DEFAULT_OUTPUT = PROJECT_ROOT / "evaluations" / "cpt_comparison.json"
KANNADA_RE = re.compile(r"[\u0C80-\u0CFF]")
WORD_RE = re.compile(r"\S+")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--adapter", default=str(DEFAULT_ADAPTER))
    parser.add_argument("--checkpoint", help="Full model checkpoint to compare against base.")
    parser.add_argument("--trained-label", default="trained")
    parser.add_argument("--validation-file", default=str(DEFAULT_VALIDATION))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--max-new-tokens", type=int, default=150)
    return parser.parse_args()


def load_validation_texts(path):
    with open(path, "r", encoding="utf-8") as file:
        return [json.loads(line)["text"] for line in file]


def load_model(model_name, adapter, checkpoint, device):
    model_path = checkpoint or model_name
    tokenizer_path = adapter or model_path
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
    )
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    model.to(device)
    model.eval()
    return model, tokenizer


def validation_loss(model, tokenizer, texts, device, max_length=1024):
    losses = []
    with torch.no_grad():
        for text in texts:
            token_ids = tokenizer.encode(text, add_special_tokens=False)
            for start in range(0, len(token_ids) - 1, max_length):
                chunk = token_ids[start : start + max_length]
                if len(chunk) < 2:
                    continue
                inputs = torch.tensor([chunk], device=device)
                result = model(input_ids=inputs, labels=inputs)
                losses.append(float(result.loss.detach().cpu()))
    mean_loss = sum(losses) / len(losses)
    return {"loss": mean_loss, "perplexity": math.exp(mean_loss), "batches": len(losses)}


def generate(model, tokenizer, prompt, max_new_tokens, device):
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
    return tokenizer.decode(
        output_ids[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
    ).strip()


def response_texts(model, tokenizer, device, max_new_tokens):
    results = {}
    for category, items in TEST_BATTERY.items():
        category_results = []
        for item in items:
            if isinstance(item, list):
                history = ""
                turns = []
                for turn in item:
                    prompt = history + turn + "\n"
                    response = generate(model, tokenizer, prompt, max_new_tokens, device)
                    turns.append({"prompt": turn, "response": response})
                    history += f"{turn}\n{response}\n"
                category_results.append({"turns": turns})
            else:
                category_results.append({
                    "prompt": item,
                    "response": generate(model, tokenizer, item, max_new_tokens, device),
                })
        results[category] = category_results
    return results


def flatten_responses(category_results):
    values = []
    for item in category_results:
        if "turns" in item:
            values.extend(turn["response"] for turn in item["turns"])
        else:
            values.append(item["response"])
    return values


def proxy_metrics(results):
    metrics = {}
    for category, category_results in results.items():
        responses = flatten_responses(category_results)
        all_text = " ".join(responses)
        words = WORD_RE.findall(all_text)
        unique_ratio = len(set(words)) / len(words) if words else 0.0
        kannada_chars = len(KANNADA_RE.findall(all_text))
        non_space = len(re.findall(r"\S", all_text))
        metric = {
            "responses": len(responses),
            "nonempty_rate": sum(bool(value) for value in responses) / len(responses),
            "kannada_char_ratio": kannada_chars / non_space if non_space else 0.0,
            "unique_word_ratio": unique_ratio,
        }
        if category == "kannada_qa":
            metric["expected_answer_rate"] = sum(
                "ಬೆಂಗಳೂರು" in value or "Bengaluru" in value for value in responses
            ) / len(responses)
        elif category == "conversation_context_retention":
            metric["name_retention_rate"] = sum("ಕುಮಾರ್" in value for value in responses) / len(responses)
        elif category == "reasoning_kannada":
            metric["answer_7_rate"] = sum("7" in value or "೭" in value for value in responses) / len(responses)
        metrics[category] = metric
    return metrics


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    validation_texts = load_validation_texts(args.validation_file)
    output = {
        "model": args.model,
        "adapter": args.adapter if not args.checkpoint else None,
        "checkpoint": args.checkpoint,
        "device": device,
        "runs": {},
    }

    trained_label = args.trained_label
    for label, adapter, checkpoint in (
        ("base", None, None),
        (trained_label, args.adapter if not args.checkpoint else None, args.checkpoint),
    ):
        print(f"Evaluating {label} on {device} ...")
        model, tokenizer = load_model(args.model, adapter, checkpoint, device)
        loss = validation_loss(model, tokenizer, validation_texts, device)
        generations = response_texts(model, tokenizer, device, args.max_new_tokens)
        output["runs"][label] = {
            "validation": loss,
            "generations": generations,
            "proxy_metrics": proxy_metrics(generations),
        }
        del model, tokenizer
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    output["manual_scoring_template"] = {
        category: {
            "fluency": None,
            "grammar": None,
            "vocabulary": None,
            "instruction_following": None,
            "notes": "Score 1-5 after reading both model outputs."
        }
        for category in TEST_BATTERY
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved comparison to {output_path}")


if __name__ == "__main__":
    main()