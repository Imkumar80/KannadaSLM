import json
import matplotlib.pyplot as plt
from pathlib import Path

# Setup style
plt.style.use('dark_background')

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
json_path = PROJECT_ROOT / "evaluations" / "lumma" / "scaling_law_eval.json"
out_path = PROJECT_ROOT / "evaluations" / "lumma" / "final_scaling_curve.png"

with open(json_path, 'r', encoding='utf-8') as f:
    data = json.load(f)

# Data for LR ablation at 10M
lr_names = ["10M (LR=5e-6)", "10M (LR=1e-5)", "10M (LR=2e-5)"]
lr_ppls = [data[name]["perplexity"] for name in lr_names]
lrs = ["5e-6", "1e-5", "2e-5"]

# Data for Token Scaling at LR 2e-5
scale_names = ["Base (0)", "10M (LR=2e-5)", "26.7M (LR=2e-5)"]
scale_ppls = [data[name]["perplexity"] for name in scale_names]
tokens = ["0", "10M", "26.7M"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle('Lumma-0.6B CPT Evaluation (Validation Set: ~1.3M Tokens)', fontsize=16, fontweight='bold', color='white', y=1.02)

# Plot 1: Learning Rate Ablation (10M Tokens)
bars1 = ax1.bar(lrs, lr_ppls, color='#00d2ff', alpha=0.8, edgecolor='white', linewidth=1.5)
ax1.set_title('Learning Rate Ablation (10M Tokens)', fontsize=14, pad=15)
ax1.set_ylabel('Validation Perplexity (Lower is Better)', fontsize=12)
ax1.set_xlabel('Learning Rate', fontsize=12)
ax1.set_ylim(15, 30)

for bar in bars1:
    height = bar.get_height()
    ax1.annotate(f'{height:.2f}',
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),  
                textcoords="offset points",
                ha='center', va='bottom', fontsize=12, fontweight='bold', color='white')

# Plot 2: Token Scaling Law (LR = 2e-5)
ax2.plot(tokens, scale_ppls, marker='o', markersize=10, linewidth=3, color='#ff007f')
ax2.set_title('Data Scaling Law (LR = 2e-5)', fontsize=14, pad=15)
ax2.set_ylabel('Validation Perplexity (Lower is Better)', fontsize=12)
ax2.set_xlabel('Total CPT Tokens', fontsize=12)

# Fill between for visual flair
ax2.fill_between(tokens, scale_ppls, 85, color='#ff007f', alpha=0.1)
ax2.set_ylim(10, 85)

for i, txt in enumerate(scale_ppls):
    ax2.annotate(f'{txt:.2f}', (tokens[i], scale_ppls[i]), xytext=(0, 10), textcoords="offset points", ha='center', fontsize=12, fontweight='bold', color='white')

plt.tight_layout()
plt.savefig(out_path, dpi=200, bbox_inches='tight', facecolor=fig.get_facecolor())
print(f"Saved plot to {out_path}")
