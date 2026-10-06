# KannadaSLM Paper — Frozen Evaluation Protocol

Status: **Draft to freeze before final SFT evaluation**

## 1. Research question

Can a small Indic-oriented foundation model be adapted to Kannada through continual pretraining and targeted SFT, and do language-modeling improvements translate into useful task behavior?

## 2. Model conditions

Evaluate, where available, the following conditions:

1. Lumma-0.6B Base — M0
2. Lumma-0.6B + Kannada CPT
3. Lumma-0.6B + Kannada CPT + SFT
4. Lumma-0.6B-Instruct — external baseline

Do not claim a condition was evaluated until its checkpoint and exact configuration are recorded.

## 3. Evaluation categories

Use the same prompt set for every comparable model.

### A. Kannada language generation
- Fluency
- Grammaticality
- Native Kannada quality
- Code-mixing / Kanglish naturalness

### B. Factual QA
- Short-answer Kannada questions
- Answer correctness
- Unsupported/irrelevant continuation rate

### C. Instruction following
- Direct instruction adherence
- Response relevance
- Appropriate response length
- Ability to stop at the requested answer

### D. Translation
- English → Kannada
- Kannada → English where appropriate
- Semantic preservation
- Language correctness

### E. Reasoning
- Simple arithmetic
- Short logical questions
- Multi-step reasoning where supported by the model

Important: reasoning scores must be reported separately from language fluency. A fluent continuation is not evidence of solving the task.

### F. Code / technical prompts
- Simple coding requests
- Explanation of technical concepts
- Kannada-English technical code-mixing

### G. Generation stability
- EOS/termination rate
- Repetition rate
- Degenerate-output rate
- Output length

## 4. Decoding protocol

For the primary comparison, keep decoding parameters fixed across models.

Record:
- temperature
- top_p
- max_new_tokens
- repetition_penalty
- do_sample / greedy mode
- random seed when sampling

Do not tune decoding separately for individual models before the primary comparison.

If a decoding intervention is studied, report it as a separate experiment rather than silently replacing the primary protocol.

## 5. Perplexity

Report validation loss and perplexity on the same frozen validation set whenever tokenizer/model compatibility allows it.

PPL is a language-modeling metric and must not be presented as a direct measure of instruction following, factual accuracy, or reasoning.

## 6. Repetition and termination

Report at minimum:
- bigram repetition rate
- trigram repetition rate
- unique-word ratio
- EOS success rate
- degenerate-output count/rate

Use the same definitions across checkpoints.

## 7. Human/automatic scoring

For generated-answer tasks, preserve:
- raw model output
- prompt
- expected answer/reference when applicable
- scoring method
- model/checkpoint identifier
- decoding configuration

Do not overwrite raw generations after scoring.

## 8. Required final comparison

The final paper table should compare, where data exists:

| Model | PPL | QA | Instruction | Translation | Reasoning | Code | EOS | Repetition |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Lumma Base | | | | | | | | |
| Lumma-Instruct | | | | | | | | |
| Lumma + CPT | | | | | | | | |
| Lumma + CPT + SFT | | | | | | | | |

## 9. Reproducibility record

Every experiment must record:
- Git commit SHA
- model identifier
- checkpoint path or Hub identifier
- tokenizer identifier
- dataset/version identifier
- number of documents
- characters
- tokens
- context length
- learning rate
- scheduler
- warmup
- batch/effective batch size
- training steps/epochs
- precision
- hardware
- evaluation protocol version

## 10. Claims discipline

Use:
- "generation degeneration"
- "behavioral degradation"
- "task-performance gap"

Do not claim "catastrophic forgetting" unless a controlled experiment establishes it.

Do not claim a learning-rate choice was selected by ablation unless the ablation was actually completed.

Do not claim superiority over another model unless the same evaluation protocol supports the comparison.
