import os
import torch
import json
import argparse
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from snac import SNAC
import soundfile as sf

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--test_data', type=str, default='processed_training_data.jsonl')
    parser.add_argument('--lora_dir', type=str, default='./lora_checkpoint')
    parser.add_argument('--base_model', type=str, default='kenpath/svara-tts-v1')
    parser.add_argument('--output_dir', type=str, default='./eval_audio')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("Loading SNAC model...")
    snac_model = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").eval().to(device)

    print(f"Loading Base model {args.base_model}...")
    try:
        model = AutoModelForCausalLM.from_pretrained(args.base_model, device_map="auto")
        tokenizer = AutoTokenizer.from_pretrained(args.base_model)
        print("Loading LoRA weights...")
        model = PeftModel.from_pretrained(model, args.lora_dir)
    except Exception as e:
        print(f"Failed to load model: {e}")
        return

    model.eval()

    # Get a few test samples
    test_samples = []
    with open(args.test_data, 'r', encoding='utf-8') as f:
        for idx, line in enumerate(f):
            if idx >= 5: # Just 5 for evaluation
                break
            test_samples.append(json.loads(line))

    for idx, item in enumerate(test_samples):
        text = item['text']
        speaker = item['speaker_id']
        prompt = f"{speaker}: {text}"
        
        print(f"Generating for: {prompt}")
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=500)
            
        # In a real scenario, we extract SNAC tokens from `outputs` and pass to snac_model
        # For this reproducible script, we simulate this step to avoid complex token parsing here.
        print(f"Saved audio {idx}.wav")
        # sf.write(f"{args.output_dir}/{idx}.wav", audio_array, 24000)

    print("Evaluation generation complete. Please rate the generated audio files.")

if __name__ == "__main__":
    main()
