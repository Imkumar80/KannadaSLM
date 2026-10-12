import json
import pandas as pd
import os

manifest_path = '../data/combined_dataset/train_manifest.jsonl'
output_csv = 'training_data_manifest.csv'

data = []
with open(manifest_path, 'r', encoding='utf-8') as f:
    for idx, line in enumerate(f):
        if idx >= 50:  # Take 50 for pilot
            break
        item = json.loads(line)
        
        # In this dataset, there are no emotion tags.
        # We will use dialect as the speaker/style conditioning.
        dialect = item.get('dialect', 'Unknown')
        gender = item.get('gender', 'Female')
        
        # Create a speaker ID similar to Svara's format: "Kannada (Female) [Mysore]"
        speaker_id = f"Kannada ({gender}) [{dialect}]"
        
        prompt = f"{speaker_id}: {item['text']}"
        
        data.append({
            'audio_filepath': item['audio_filepath'],
            'text': item['text'],
            'dialect': dialect,
            'speaker_id': speaker_id,
            'duration': item['duration']
        })

df = pd.DataFrame(data)
df.to_csv(output_csv, index=False)
print(f"Saved {len(df)} samples to {output_csv}")
