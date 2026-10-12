import torch
from torch.utils.data import Dataset
import json

# Svara Token constants
BOS_TOKEN = 128000
END_OF_TURN = 128009
START_OF_HUMAN = 128259
END_OF_HUMAN = 128260
START_OF_AI = 128261
START_OF_SPEECH = 128257
END_OF_SPEECH = 128258
END_OF_AI = 128262
AUDIO_TOKEN = 156939
PAD_TOKEN = 128263

class SvaraSpeechDataset(Dataset):
    def __init__(self, preprocessed_jsonl, tokenizer, max_seq_len=768):
        self.data = []
        with open(preprocessed_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.data.append(json.loads(line))
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        prompt_str = item["prompt"]
        audio_tokens = item["audio_tokens"]

        # 1. Encode text prompt
        text_ids = self.tokenizer(prompt_str, add_special_tokens=False).input_ids
        prompt_tokens = (
            [BOS_TOKEN, START_OF_HUMAN, AUDIO_TOKEN] +
            text_ids +
            [END_OF_HUMAN, END_OF_TURN, START_OF_AI, START_OF_SPEECH]
        )

        # 2. Target audio tokens with proper speech terminators
        target_tokens = audio_tokens + [END_OF_SPEECH, END_OF_AI, END_OF_TURN]

        # 3. Concatenate
        input_ids = prompt_tokens + target_tokens
        # 4. Mask prompt tokens with -100 so loss is ONLY computed on speech generation
        labels = [-100] * len(prompt_tokens) + target_tokens

        # Truncate if exceeding max_seq_len
        if len(input_ids) > self.max_seq_len:
            input_ids = input_ids[:self.max_seq_len]
            labels = labels[:self.max_seq_len]

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.int64),
            "labels": torch.tensor(labels, dtype=torch.int64),
        }

def svara_data_collator(features):
    max_len = max(len(f["input_ids"]) for f in features)
    
    batch_input_ids = []
    batch_attention_mask = []
    batch_labels = []

    for f in features:
        inp = f["input_ids"]
        lbl = f["labels"]
        pad_len = max_len - len(inp)

        # Pad with PAD_TOKEN for inputs, -100 for labels
        padded_inp = torch.cat([inp, torch.full((pad_len,), PAD_TOKEN, dtype=torch.int64)])
        attn_mask = torch.cat([torch.ones(len(inp), dtype=torch.int64), torch.zeros(pad_len, dtype=torch.int64)])
        padded_lbl = torch.cat([lbl, torch.full((pad_len,), -100, dtype=torch.int64)])

        batch_input_ids.append(padded_inp)
        batch_attention_mask.append(attn_mask)
        batch_labels.append(padded_lbl)

    return {
        "input_ids": torch.stack(batch_input_ids),
        "attention_mask": torch.stack(batch_attention_mask),
        "labels": torch.stack(batch_labels),
    }
