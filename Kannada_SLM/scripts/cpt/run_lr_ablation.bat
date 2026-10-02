@echo off
echo Starting LR Ablation: 1e-5
c:\Users\ug-ise\Kannada_SLM\.venv\Scripts\python.exe scripts\cpt\train_cpt.py --config configs\lumma_cpt.yaml --learning-rate 1e-5 --output-dir checkpoints\lumma\M1-Lumma-10M-LR1e5 --validation-file data\cpt\validation_large_fixed.jsonl
echo Starting LR Ablation: 5e-6
c:\Users\ug-ise\Kannada_SLM\.venv\Scripts\python.exe scripts\cpt\train_cpt.py --config configs\lumma_cpt.yaml --learning-rate 5e-6 --output-dir checkpoints\lumma\M1-Lumma-10M-LR5e6 --validation-file data\cpt\validation_large_fixed.jsonl
echo Done!
