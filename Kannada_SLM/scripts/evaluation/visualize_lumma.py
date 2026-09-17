import json
import os
import matplotlib.pyplot as plt
import numpy as np

def load_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

def main():
    os.makedirs('evaluations/visualization', exist_ok=True)
    
    # 1. Loss and Perplexity (Base vs 10M)
    base_loss_data = load_json('evaluations/lumma/baseline_base_loss.json')
    cpt10m_loss_data = load_json('evaluations/lumma/M1-Lumma-10M_loss.json')
    
    labels = ['Lumma-Base', 'M1-Lumma-10M']
    losses = [base_loss_data['loss'], cpt10m_loss_data['loss']]
    perplexities = [base_loss_data['perplexity'], cpt10m_loss_data['perplexity']]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))
    
    # Loss Plot
    bars = ax1.bar(labels, losses, color=['#ff9999', '#66b3ff'])
    ax1.set_title('Validation Loss on Held-out Kannada Corpus')
    ax1.set_ylabel('Loss')
    for bar in bars:
        height = bar.get_height()
        ax1.annotate(f'{height:.2f}', xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points", ha='center', va='bottom')
                    
    # Perplexity Plot
    bars2 = ax2.bar(labels, perplexities, color=['#ff9999', '#66b3ff'])
    ax2.set_title('Perplexity on Held-out Kannada Corpus')
    ax2.set_ylabel('Perplexity')
    for bar in bars2:
        height = bar.get_height()
        ax2.annotate(f'{height:.2f}', xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points", ha='center', va='bottom')
                    
    plt.tight_layout()
    plt.savefig('evaluations/visualization/lumma_loss_ppl.png', dpi=300)
    print("Saved evaluations/visualization/lumma_loss_ppl.png")
    
    # 2. Kannada Ratio (Base vs 10M)
    base_eval = load_json('evaluations/lumma/baseline_base_eval.json')
    cpt10m_eval = load_json('evaluations/lumma/M1-Lumma-10M_eval.json')
    
    categories = list(base_eval['categories'].keys())
    base_kn_ratios = []
    cpt10m_kn_ratios = []
    
    for cat in categories:
        # Average KN ratio for the category
        base_cat_ratios = []
        for p in base_eval['categories'][cat]:
            if 'text_metrics' in p:
                base_cat_ratios.append(p['text_metrics']['kannada_char_ratio'])
            elif 'turns' in p:
                # conversation
                for t in p['turns']:
                    if 'text_metrics' in t:
                        base_cat_ratios.append(t['text_metrics']['kannada_char_ratio'])
        base_kn_ratios.append(np.mean(base_cat_ratios) if base_cat_ratios else 0.0)
        
        cpt10m_cat_ratios = []
        for p in cpt10m_eval['categories'][cat]:
            if 'text_metrics' in p:
                cpt10m_cat_ratios.append(p['text_metrics']['kannada_char_ratio'])
            elif 'turns' in p:
                # conversation
                for t in p['turns']:
                    if 'text_metrics' in t:
                        cpt10m_cat_ratios.append(t['text_metrics']['kannada_char_ratio'])
        cpt10m_kn_ratios.append(np.mean(cpt10m_cat_ratios) if cpt10m_cat_ratios else 0.0)
        
    x = np.arange(len(categories))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(14, 6))
    rects1 = ax.bar(x - width/2, base_kn_ratios, width, label='Lumma-Base', color='#ff9999')
    rects2 = ax.bar(x + width/2, cpt10m_kn_ratios, width, label='M1-Lumma-10M', color='#66b3ff')
    
    ax.set_ylabel('Kannada Character Ratio')
    ax.set_title('Kannada Identity Retention by Prompt Category')
    ax.set_xticks(x)
    ax.set_xticklabels(categories, rotation=45, ha='right')
    ax.legend()
    
    plt.tight_layout()
    plt.savefig('evaluations/visualization/lumma_kn_ratio.png', dpi=300)
    print("Saved evaluations/visualization/lumma_kn_ratio.png")

if __name__ == '__main__':
    main()
