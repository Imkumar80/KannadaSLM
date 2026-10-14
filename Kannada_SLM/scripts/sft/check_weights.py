import os
import sys

sys.stdout.reconfigure(encoding="utf-8")
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from transformers import AutoModelForCausalLM

p = "checkpoints/M1-100M-SFT/final"
print(f"Loading model from {p}...")
m = AutoModelForCausalLM.from_pretrained(
    p,
    trust_remote_code=True,
)

print("Tied embeddings:", m.config.tie_word_embeddings)
print("Input embedding shape:", tuple(m.get_input_embeddings().weight.shape))
head = m.get_output_embeddings()
print("Output head:", type(head).__name__ if head is not None else None)
if head is not None and hasattr(head, "weight"):
    print("Output head shape:", tuple(head.weight.shape))
    print(
        "Same input/output weight:",
        head.weight.data_ptr() == m.get_input_embeddings().weight.data_ptr(),
    )
