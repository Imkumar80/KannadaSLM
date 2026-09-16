"""Kannada Eval v1 — Standardized test battery for KannadaSLM.

This module defines the fixed evaluation prompts and categories used
across all experiments (Qwen, Lumma, Base, CPT, SFT).

Imported by evaluate_baseline.py and evaluate_cpt.py.
"""

# ---------------------------------------------------------------------------
# Eval v1 test battery
#
# Categories:
#   - Generation: open-ended Kannada text production
#   - QA: factual question answering
#   - Grammar: error correction
#   - Vocabulary: word meaning / definition
#   - Context retention: multi-turn name recall
#   - Code mixing: Kannada-English mixed input
#   - Reasoning: logical / arithmetic in Kannada
#   - Summarization: condensing Kannada passages
#   - Translation: bidirectional EN↔KN
#   - Repetition resistance: diversity under constrained output
#   - English comparison: same tasks in English as control
# ---------------------------------------------------------------------------

TEST_BATTERY = {
    "kannada_generation": [
        "ಕರ್ನಾಟಕದ ಬಗ್ಗೆ ಒಂದು ಚಿಕ್ಕ ಪ್ಯಾರಾಗ್ರಾಫ್ ಬರೆಯಿರಿ.",
    ],
    "kannada_qa": [
        "ಕರ್ನಾಟಕದ ರಾಜಧಾನಿ ಯಾವುದು?",
    ],
    "kannada_grammar": [
        "ಈ ವಾಕ್ಯವನ್ನು ಸರಿಪಡಿಸಿ: ನಾನು ನಿನ್ನೆ ಶಾಲೆಗೆ ಹೋಗುತ್ತಾನೆ.",
    ],
    "kannada_vocabulary": [
        "'ಮಳೆ' ಪದದ ಅರ್ಥವನ್ನು ಸರಳ ಕನ್ನಡದಲ್ಲಿ ಹೇಳಿ.",
    ],
    "conversation_context_retention": [
        ["ನನ್ನ ಹೆಸರು ಕುಮಾರ್.", "ನನ್ನ ಹೆಸರು ಏನು?"],
    ],
    "code_mixing": [
        "ನಾಳೆ project submit ಮಾಡಬೇಕು.",
        "ಈ model ಅನ್ನು fine-tune ಮಾಡೋಣ.",
        "ನನಗೆ ಈ code ಅರ್ಥ ಆಗ್ತಿಲ್ಲ.",
    ],
    "reasoning_kannada": [
        "ರಮೇಶ್ ಬಳಿ 10 ಮಾವಿನಹಣ್ಣುಗಳಿವೆ. ಅವನು 3 ಹಣ್ಣುಗಳನ್ನು ಕೊಟ್ಟನು. "
        "ಅವನ ಬಳಿ ಎಷ್ಟು ಉಳಿದವು?",
    ],
    "math_kannada": [
        "ಒಂದು ಪುಸ್ತಕದ ಬೆಲೆ 25 ರೂಪಾಯಿ. 4 ಪುಸ್ತಕಗಳ ಬೆಲೆ ಎಷ್ಟು?",
    ],
    "summarization_kannada": [
        "ಈ ಪಠ್ಯವನ್ನು ಒಂದು ವಾಕ್ಯದಲ್ಲಿ ಸಂಕ್ಷಿಪ್ತಗೊಳಿಸಿ: ರವಿ ಪ್ರತಿದಿನ ಬೆಳಿಗ್ಗೆ ಶಾಲೆಗೆ ಹೋಗುತ್ತಾನೆ. ಅವನು ಗಣಿತವನ್ನು ಇಷ್ಟಪಡುತ್ತಾನೆ. "
        "ಸಂಜೆಯಲ್ಲಿ ಅವನು ತನ್ನ ಸ್ನೇಹಿತರೊಂದಿಗೆ ಆಟವಾಡುತ್ತಾನೆ.",
    ],
    "translation_en_to_kn": [
        "Translate into Kannada: The farmer is working in the field.",
    ],
    "translation_kn_to_en": [
        "Translate into English: ನಾನು ಇಂದು ಪುಸ್ತಕವನ್ನು ಓದುತ್ತಿದ್ದೇನೆ.",
    ],
    "repetition_resistance": [
        "ಕರ್ನಾಟಕದ ಪ್ರಕೃತಿ ಬಗ್ಗೆ ಎರಡು ವಿಭಿನ್ನ ವಾಕ್ಯಗಳನ್ನು ಬರೆಯಿರಿ.",
    ],
    "english_comparison": [
        "Write a short paragraph about Karnataka.",
        "What is the capital of Karnataka?",
        "Ramesh has 10 mangoes. He gave away 3 mangoes. How many does he have left?",
    ],
}
