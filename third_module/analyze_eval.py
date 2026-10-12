import pandas as pd
import numpy as np

meta = pd.read_excel('Metadata.xlsx')
evals = pd.read_excel('Evaluation.xlsx')

merged = pd.merge(meta, evals, on='id')

metrics = ['Pronunciation', 'naturalness', 'pauses', 'pitch', 'emotion', 'slang']
for m in metrics:
    merged[m] = pd.to_numeric(merged[m], errors='coerce')

cat_summary = merged.groupby('Category')[metrics].mean().round(2)

print("Category-wise Summary:")
print(cat_summary)

print("\nOverall Summary:")
print(merged[metrics].mean().round(2))

# Let's also output to a markdown file
with open('baseline_report.md', 'w') as f:
    f.write("# Baseline Report - Svara-TTS v1\n\n")
    f.write("## Category-wise Human Evaluation Scores\n\n")
    f.write(cat_summary.to_markdown())
    f.write("\n\n## Overall Summary\n\n")
    f.write(merged[metrics].mean().round(2).to_frame(name='Average Score').to_markdown())
