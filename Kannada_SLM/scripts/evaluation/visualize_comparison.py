import json
import os
import matplotlib.pyplot as plt
import numpy as np

def load_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

def main():
    os.makedirs('evaluations/visualization', exist_ok=True)
    
    # 1. Validation Loss comparison
    lumma_base = load_json('evaluations/lumma/baseline_base_loss.json')
    lumma_10m = load_json('evaluations/lumma/M1-Lumma-10M_loss.json')
    qwen_base = load_json('evaluations/qwen/baseline_base_loss.json')
    qwen_10m = load_json('evaluations/qwen/M1-Qwen-10M_loss.json')
    
    labels = ['Base', '10M CPT']
    lumma_losses = [lumma_base['loss'], lumma_10m['loss']]
    qwen_losses = [qwen_base['loss'], qwen_10m['loss']]
    
    x = np.arange(len(labels))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(8, 6))
    rects1 = ax.bar(x - width/2, lumma_losses, width, label='Lumma (0.6B)', color='#ff9999')
    rects2 = ax.bar(x + width/2, qwen_losses, width, label='Qwen (1.5B)', color='#66b3ff')
    
    ax.set_ylabel('Validation Loss')
    ax.set_title('Kannada Validation Loss: Base vs 10M CPT')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    
    for rects in [rects1, rects2]:
        for bar in rects:
            height = bar.get_height()
            ax.annotate(f'{height:.2f}', xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points", ha='center', va='bottom')
                        
    plt.tight_layout()
    plt.savefig('evaluations/visualization/comparison_loss.png', dpi=300)
    print("Saved evaluations/visualization/comparison_loss.png")
    
    # 2. Kannada Character Ratio (10M Models)
    lumma_10m_eval = load_json('evaluations/lumma/M1-Lumma-10M_eval.json')
    qwen_10m_eval = load_json('evaluations/qwen/M1-Qwen-10M_eval.json')
    
    categories = list(lumma_10m_eval['categories'].keys())
    lumma_kn_ratios = []
    qwen_kn_ratios = []
    
    for cat in categories:
        # Lumma
        l_ratios = []
        for p in lumma_10m_eval['categories'][cat]:
            if 'text_metrics' in p:
                l_ratios.append(p['text_metrics']['kannada_char_ratio'])
            elif 'turns' in p:
                for t in p['turns']:
                    if 'text_metrics' in t:
                        l_ratios.append(t['text_metrics']['kannada_char_ratio'])
        lumma_kn_ratios.append(np.mean(l_ratios) if l_ratios else 0.0)
        
        # Qwen
        q_ratios = []
        for p in qwen_10m_eval['categories'][cat]:
            if 'text_metrics' in p:
                q_ratios.append(p['text_metrics']['kannada_char_ratio'])
            elif 'turns' in p:
                for t in p['turns']:
                    if 'text_metrics' in t:
                        q_ratios.append(t['text_metrics']['kannada_char_ratio'])
        qwen_kn_ratios.append(np.mean(q_ratios) if q_ratios else 0.0)
        
    x = np.arange(len(categories))
    
    fig, ax = plt.subplots(figsize=(14, 6))
    rects1 = ax.bar(x - width/2, lumma_kn_ratios, width, label='Lumma-10M', color='#ff9999')
    rects2 = ax.bar(x + width/2, qwen_kn_ratios, width, label='Qwen-10M', color='#66b3ff')
    
    ax.set_ylabel('Kannada Character Ratio')
    ax.set_title('Kannada Identity Retention by Category (10M CPT Models)')
    ax.set_xticks(x)
    ax.set_xticklabels(categories, rotation=45, ha='right')
    ax.legend()
    
    plt.tight_layout()
    plt.savefig('evaluations/visualization/comparison_kn_ratio.png', dpi=300)
    print("Saved evaluations/visualization/comparison_kn_ratio.png")

if __name__ == '__main__':
    main()
