import os
import torch
import json
import argparse
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, default='processed_training_data.jsonl')
    parser.add_argument('--output_dir', type=str, default='./lora_checkpoint')
    parser.add_argument('--model_id', type=str, default='kenpath/svara-tts-v1')
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--pilot', action='store_true', help='Run in pilot mode (1 epoch, few steps)')
    args = parser.parse_args()

    # Hardware check
    if not torch.cuda.is_available():
        print("Warning: CUDA is not available. Fine-tuning an LLM on CPU is extremely slow.")
        print("Exiting to prevent system freeze.")
        return
        
    vram = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"Detected GPU VRAM: {vram:.2f} GB")
    if vram < 16.0:
        print("Warning: Less than 16GB VRAM detected. Model may OOM during training.")

    print(f"Loading model {args.model_id}...")
    try:
        model = AutoModelForCausalLM.from_pretrained(
            args.model_id,
            torch_dtype=torch.float16,
            device_map="auto",
        )
        tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    except Exception as e:
        print(f"Failed to load model: {e}")
        return

    config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    model = get_peft_model(model, config)
    model.print_trainable_parameters()

    # Dummy Dataset for pilot
    class SvaraDataset(torch.utils.data.Dataset):
        def __init__(self, data_path, tokenizer):
            self.data = []
            with open(data_path, 'r', encoding='utf-8') as f:
                for line in f:
                    self.data.append(json.loads(line))
            self.tokenizer = tokenizer

        def __len__(self):
            return len(self.data)

        def __getitem__(self, i):
            item = self.data[i]
            # Mocking tokenization for the audio tokens + text prompt
            prompt = f"{item['speaker_id']}: {item['text']}"
            tokens = self.tokenizer(prompt, return_tensors='pt', padding='max_length', max_length=128, truncation=True)
            return {
                'input_ids': tokens['input_ids'][0],
                'attention_mask': tokens['attention_mask'][0],
                'labels': tokens['input_ids'][0]
            }

    dataset = SvaraDataset(args.data, tokenizer)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        num_train_epochs=1 if args.pilot else args.epochs,
        max_steps=5 if args.pilot else -1, # Small pilot
        logging_steps=1,
        save_steps=10 if not args.pilot else 5,
        fp16=True,
        optim="adamw_torch"
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
    )

    print("Starting training...")
    trainer.train()
    
    print(f"Saving checkpoint to {args.output_dir}")
    trainer.save_model(args.output_dir)

if __name__ == "__main__":
    main()
