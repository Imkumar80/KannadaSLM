"""Compare Base Qwen and LoRA-CPT on short Kannada continuations."""

import argparse
import gc
import json
import re
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B"
DEFAULT_ADAPTER = PROJECT_ROOT / "checkpoints" / "M1-cpt-100k"
DEFAULT_OUTPUT = PROJECT_ROOT / "evaluations" / "continuation_comparison.json"
PROMPTS = {
    "capital_fragment": {
        "prompt": "ಕರ್ನಾಟಕದ ರಾಜಧಾನಿ",
        "expected_terms": ["ಬೆಂಗಳೂರು", "ಬೆಂಗಳೂರಿನ"],
    },
    "city_fragment": {
        "prompt": "ಬೆಂಗಳೂರು ಕರ್ನಾಟಕದ",
        "expected_terms": ["ರಾಜಧಾನಿ"],
    },
}
DECODING = {
    "greedy": {
        "do_sample": False,
        "repetition_penalty": 1.0,
    },
    "sampled_controlled": {
        "do_sample": True,
        "temperature": 0.7,
        "top_p": 0.9,
        "repetition_penalty": 1.1,
    },
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--adapter", default=str(DEFAULT_ADAPTER))
    parser.add_argument("--checkpoint", help="Full model checkpoint to compare against base.")
    parser.add_argument("--trained-label", default="trained")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--max-new-tokens", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_model(model_name, adapter, checkpoint, device):
    model_path = checkpoint or model_name
    tokenizer = AutoTokenizer.from_pretrained(adapter or model_path)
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


def repetition_ratio(text):
    words = re.findall(r"\S+", text)
    if len(words) < 2:
        return 0.0
    repeated = sum(left == right for left, right in zip(words, words[1:]))
    return repeated / (len(words) - 1)


def generate(model, tokenizer, prompt, settings, max_new_tokens, device):
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    generation_settings = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tokenizer.pad_token_id or tokenizer.eos_token_id,
        **settings,
    }
    with torch.no_grad():
        output_ids = model.generate(**inputs, **generation_settings)
    response = tokenizer.decode(
        output_ids[0][inputs["input_ids"].shape[1] :],
        skip_special_tokens=True,
    ).strip()
    return response


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    output = {"device": device, "prompts": PROMPTS, "decoding": DECODING, "runs": {}}

    for label, adapter, checkpoint in (
        ("base", None, None),
        (args.trained_label, args.adapter if not args.checkpoint else None, args.checkpoint),
    ):
        print(f"Evaluating {label} on {device} ...")
        model, tokenizer = load_model(args.model, adapter, checkpoint, device)
        run = {}
        for decoding_name, settings in DECODING.items():
            results = {}
            for prompt_name, prompt_data in PROMPTS.items():
                response = generate(
                    model,
                    tokenizer,
                    prompt_data["prompt"],
                    settings,
                    args.max_new_tokens,
                    device,
                )
                expected = prompt_data["expected_terms"]
                results[prompt_name] = {
                    "prompt": prompt_data["prompt"],
                    "response": response,
                    "contains_expected_term": any(term in response for term in expected),
                    "repetition_ratio": repetition_ratio(response),
                }
            run[decoding_name] = results
        output["runs"][label] = run
        del model, tokenizer
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved continuation comparison to {output_path}")


if __name__ == "__main__":
    main()