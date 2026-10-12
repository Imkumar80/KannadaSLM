import librosa
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

df = pd.read_csv('Metadata.csv')
emotion_df = df[df['Category'] == 'emotion']

results = []

for index, row in emotion_df.iterrows():
    audio_id = row['id']
    audio_path = f'audio/{audio_id + 100}.wav'
    text = str(row['Text'])
    
    try:
        y, sr = librosa.load(audio_path, sr=None)
        
        # Extract F0 using Yin
        f0, voiced_flag, voiced_probs = librosa.pyin(y, fmin=librosa.note_to_hz('C2'), fmax=librosa.note_to_hz('C7'))
        f0 = f0[voiced_flag]
        
        mean_f0 = np.mean(f0) if len(f0) > 0 else 0
        std_f0 = np.std(f0) if len(f0) > 0 else 0
        
        # Duration
        duration = librosa.get_duration(y=y, sr=sr)
        
        results.append({
            'id': audio_id,
            'mean_f0': mean_f0,
            'std_f0': std_f0,
            'duration': duration,
        })
    except Exception as e:
        print(f"Error processing {audio_path}: {e}")

res_df = pd.DataFrame(results)
print("--- Pitch Analysis ---")
print(res_df)

with open('baseline_report.md', 'a') as f:
    f.write("\n## Emotion and Pitch Analysis\n\n")
    f.write("Acoustic analysis for files in the 'emotion' category:\n\n")
    f.write(res_df.to_markdown())
