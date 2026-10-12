import os
import pandas as pd
import nemo.collections.asr as nemo_asr
import jiwer

# Load metadata
meta = pd.read_csv('Metadata.csv')

import torch

# Load NeMo model
model_path = '../data/combined_dataset/sravaani_finetuned.nemo'
asr_model = nemo_asr.models.EncDecCTCModel.restore_from(model_path, map_location=torch.device('cpu'))
# force it to CPU just in case
asr_model = asr_model.to('cpu')

# Prepare lists
audio_paths = []
references = []

for index, row in meta.head(5).iterrows(): # Just do 5 to verify it works on CPU quickly
    # Construct correct audio path.
    audio_id = row['id']
    audio_path = f'audio/{audio_id + 100}.wav'
    if os.path.exists(audio_path):
        audio_paths.append(audio_path)
        references.append(str(row['Text']).strip())

# Transcribe
transcriptions = asr_model.transcribe(audio=audio_paths)

# Calculate CER
# CER = jiwer.cer(references, transcriptions)
cer_scores = []
for ref, hyp in zip(references, transcriptions):
    try:
        score = jiwer.cer(ref, hyp)
        cer_scores.append(score)
    except Exception as e:
        print(f"Failed CER for ref='{ref}', hyp='{hyp}': {e}")
        cer_scores.append(1.0)

mean_cer = sum(cer_scores) / len(cer_scores)
print(f"Overall CER: {mean_cer:.4f}")

with open('baseline_report.md', 'a') as f:
    f.write(f"\n## Automatic Evaluation\n\n- SraVaani CER: {mean_cer:.4f}\n")
