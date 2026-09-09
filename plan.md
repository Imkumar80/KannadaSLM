# KannadaSLM

## A Kannada-Native Small Language Model

**Project Type:** Kannada-focused Small Language Model (SLM)

**Primary Goal:** Build a compact language model that can understand, reason, and generate naturally in Kannada, while using Kannada as a strong language of representation and behavior rather than treating Kannada merely as an output language.

**Learning Goal:** Use the project to learn how modern language models work and how they are actually trained, adapted, evaluated, optimized, and deployed.

---

# 1. Project Vision

KannadaSLM aims to build a small, efficient language model specifically adapted for Kannada language understanding, generation, conversation, and eventually reasoning.

The project is not simply about making an existing multilingual model produce Kannada text.

It has two goals:

### Build

Create a useful Kannada-focused SLM.

### Learn

Understand the complete LLM development pipeline by implementing and studying each stage.

The model will progressively be adapted to:

1. Understand Kannada vocabulary, grammar, syntax, and morphology.
2. Learn conversational Kannada.
3. Improve Kannada instruction following.
4. Handle modern and informal Kannada.
5. Handle Kannada-English code mixing.
6. Preserve conversational context.
7. Perform useful reasoning in Kannada.
8. Generate natural Kannada responses.
9. Run efficiently on available hardware.

The overall development strategy is:

```text
Qwen2.5-0.5B Base
        ↓
Baseline + Tokenizer Study
        ↓
Kannada Data Engineering
        ↓
Kannada Continual Pretraining
        ↓
Kannada SFT
        ↓
Preference / Alignment
        ↓
Reasoning / Distillation
        ↓
Evaluation + Iteration
        ↓
Optimization
        ↓
KannadaSLM
```

The later voice system can be:

```text
Kannada Speech
      ↓
Kannada ASR
      ↓
KannadaSLM
      ↓
Kannada TTS
      ↓
Kannada Speech
```

The language model itself remains a text model; speech is an application layer around it.

---

# 2. Project Philosophy

KannadaSLM is deliberately designed as a **build-and-learn project**.

We should not treat training libraries as black boxes.

Before using an optimization framework, we should understand what it is optimizing.

The learning progression is:

```text
Python / GPU
      ↓
PyTorch
      ↓
Tokenization
      ↓
Transformer architecture
      ↓
Causal language modeling
      ↓
Loss
      ↓
Backpropagation
      ↓
Optimization
      ↓
Continual Pretraining
      ↓
SFT
      ↓
LoRA / QLoRA
      ↓
Preference Optimization
      ↓
Reasoning
      ↓
RL / GRPO
      ↓
Inference Optimization
```

The principle is:

> **Understand first, optimize second.**

Unsloth can later accelerate training and reduce memory requirements, but it should not replace understanding the underlying training process. Current Unsloth documentation supports pretraining, full fine-tuning, LoRA/QLoRA and reinforcement-learning workflows.

---

# 3. Core Design Principle

The most important project principle is:

> **Kannada should become a first-class language of the model rather than simply an output language.**

This does not mean that a Transformer literally has a separate "Kannada brain."

Neural representations are distributed across the model.

The goal is instead to make Kannada strongly represented through the model's learned representations, training data, instruction behavior, and reasoning behavior.

### Conventional multilingual behavior

A simplified conceptual pipeline might look like:

```text
Kannada Input
      ↓
Language Representation
      ↓
Potentially English-dominant reasoning
      ↓
Response Generation
      ↓
Kannada Output
```

### KannadaSLM goal

```text
Kannada Input
      ↓
Strong Kannada Representation
      ↓
Kannada Understanding
      ↓
Kannada Reasoning Behavior
      ↓
Kannada Generation
      ↓
Kannada Output
```

This is a training objective, not an assumption about a literal internal translation process.

---

# 4. High-Level Architecture

```text
                         ┌──────────────────────┐
                         │     User / System    │
                         └──────────┬───────────┘
                                    │
                                    ▼
                         ┌──────────────────────┐
                         │   Input Processing   │
                         │ Kannada / Code-mixed │
                         └──────────┬───────────┘
                                    │
                                    ▼
                         ┌──────────────────────┐
                         │      Tokenizer       │
                         │ Qwen tokenizer       │
                         └──────────┬───────────┘
                                    │
                                    ▼
                  ┌─────────────────────────────────┐
                  │          KannadaSLM Core         │
                  │                                 │
                  │       Transformer Model         │
                  │                                 │
                  │  ┌───────────────────────────┐  │
                  │  │ Embedding Layer           │  │
                  │  ├───────────────────────────┤  │
                  │  │ Transformer Blocks        │  │
                  │  ├───────────────────────────┤  │
                  │  │ Attention                 │  │
                  │  ├───────────────────────────┤  │
                  │  │ Feed Forward Networks     │  │
                  │  ├───────────────────────────┤  │
                  │  │ Normalization             │  │
                  │  └───────────────────────────┘  │
                  └───────────────┬─────────────────┘
                                  │
                                  ▼
                         ┌──────────────────────┐
                         │   Kannada Response   │
                         └──────────────────────┘
```

---

# 5. Training Architecture

The model will be developed in stages.

```text
                 ┌────────────────────┐
                 │ Qwen2.5-0.5B Base  │
                 └─────────┬──────────┘
                           │
                           ▼
                 ┌──────────────────────────┐
                 │ Baseline + Tokenizer     │
                 │ Study                    │
                 └────────────┬─────────────┘
                              │
                              ▼
                 ┌──────────────────────────┐
                 │ Kannada Data Preparation │
                 └────────────┬─────────────┘
                              │
                              ▼
                 ┌──────────────────────────┐
                 │ Continual Pretraining    │
                 │           CPT             │
                 └────────────┬─────────────┘
                              │
                              ▼
                 ┌──────────────────────────┐
                 │ Kannada Instruction SFT  │
                 └────────────┬─────────────┘
                              │
                              ▼
                 ┌──────────────────────────┐
                 │ Preference / Alignment   │
                 │ Training                 │
                 └────────────┬─────────────┘
                              │
                              ▼
                 ┌──────────────────────────┐
                 │ Reasoning / Distillation │
                 │ Optional later stage     │
                 └────────────┬─────────────┘
                              │
                              ▼
                 ┌──────────────────────────┐
                 │ Evaluation + Iteration   │
                 └────────────┬─────────────┘
                              │
                              ▼
                 ┌──────────────────────────┐
                 │ Optimization / Deployment│
                 └────────────┬─────────────┘
                              │
                              ▼
                        KannadaSLM
```

---

# 6. Stage 1 — Base Model

## Selected Base Model

**Qwen2.5-0.5B Base**

Official model:

Qwen2.5-0.5B is a 0.49B-parameter causal language model. Its model card identifies it as a pretrained base model with 24 layers, GQA attention, RoPE, SwiGLU and a 32,768-token context length. Qwen also explicitly distinguishes this model from its instruction-tuned counterpart.

The model is selected because it is small enough to experiment with repeatedly while still being a real modern Transformer language model.

### Why Base instead of Instruct?

The Instruct model has already undergone post-training.

For a project whose goal includes learning how post-training works, the base model provides a cleaner educational starting point:

```text
Qwen2.5-0.5B Base
        ↓
Kannada CPT
        ↓
Kannada SFT
        ↓
Reasoning / Alignment
```

The Qwen model card itself notes that the base model should not be treated as a finished conversational model and recommends post-training such as SFT, RLHF, or continued pretraining.

The Instruct version can still be kept as an external comparison baseline.

---

# 7. Hardware

Current project hardware:

```text
GPU:
NVIDIA RTX 6000 Ada Generation

VRAM:
~48 GB

Driver:
595.97

Reported CUDA:
13.2
```

This hardware is significantly more capable than the original T4-class assumption.

Therefore the project should not artificially constrain itself to T4-level memory limits.

The 0.5B model is intentionally small, allowing:

* rapid experiments
* multiple checkpoints
* repeated dataset experiments
* tokenizer analysis
* CPT experiments
* SFT experiments
* LoRA experiments
* reasoning experiments

The goal is experimentation speed, not simply maximum model size.

---

# 8. Development Environment

Primary environment:

```text
VS Code
   │
   ▼
Conda Environment
   │
   ├── Python 3.11
   ├── PyTorch
   ├── Transformers
   ├── Datasets
   ├── PEFT
   ├── TRL
   ├── Accelerate
   └── Unsloth
          │
          ▼
        GPU
```

Conda is the environment manager for KannadaSLM.

We will not mix this project with a `.venv`.

---

# 9. Stage 2 — Baseline Model Study

Before modifying the model, establish what the base model can already do.

Test:

### Kannada generation

```text
ಕರ್ನಾಟಕದ ಬಗ್ಗೆ ಒಂದು ಚಿಕ್ಕ ಪ್ಯಾರಾಗ್ರಾಫ್ ಬರೆಯಿರಿ.
```

### Kannada QA

```text
ಕರ್ನಾಟಕದ ರಾಜಧಾನಿ ಯಾವುದು?
```

### Conversation

```text
ನನ್ನ ಹೆಸರು ಕುಮಾರ್.
```

followed by:

```text
ನನ್ನ ಹೆಸರು ಏನು?
```

### Code mixing

```text
ನಾಳೆ project submit ಮಾಡಬೇಕು.
```

### Reasoning

Use simple Kannada math and logic problems.

### English comparison

Run equivalent English and Kannada tasks.

Record:

* Kannada fluency
* grammar
* vocabulary
* repetition
* English leakage
* code mixing
* instruction following
* context retention
* reasoning
* response quality

This becomes the baseline against which every later model is compared.

---

# 10. Stage 3 — Tokenizer Study

Before CPT, study the tokenizer.

Pipeline:

```text
Kannada Text
     ↓
Tokenizer
     ↓
Token IDs
```

For example:

```text
ಕನ್ನಡದಲ್ಲಿ
```

may be represented by multiple tokens.

The purpose is not to assume that more tokens automatically means poor Kannada capability.

Instead, we measure tokenizer behavior.

## Measurements

Compare:

```text
English characters / token
Kannada characters / token

English words / token
Kannada words / token

Common Kannada words
Rare Kannada words
Kannada + English code-mixing
```

We will create a tokenizer analysis script.

---

# 11. What You Learn From the Tokenizer Stage

This stage teaches:

* vocabulary
* token IDs
* subword tokenization
* tokenizer vocabulary
* sequence length
* token efficiency
* context windows
* relationship between text and model input

Conceptually:

```text
Raw Kannada
      ↓
Unicode characters
      ↓
Tokenizer
      ↓
Token IDs
      ↓
Embeddings
      ↓
Transformer
```

This becomes the foundation for understanding the rest of the model.

---

# 12. Stage 4 — Kannada Data Engineering

Raw data should never go directly into training.

Final pipeline:

```text
Raw Kannada Data
       ↓
Language Filtering
       ↓
Unicode Normalization
       ↓
Deduplication
       ↓
Quality Filtering
       ↓
Toxic / Spam Filtering
       ↓
Length Filtering
       ↓
Kannada Quality Scoring
       ↓
Train / Validation Split
       ↓
Tokenization
       ↓
Training Dataset
```

---

# 13. Kannada Data Categories

## 13.1 General Kannada

Potential sources include legally usable:

* books
* articles
* educational material
* encyclopedic content
* public-domain literature
* websites with appropriate licensing
* other openly licensed Kannada resources

Data licensing must be checked before inclusion in a training dataset.

---

# 14. Conversational Kannada

The dataset should contain naturally occurring conversational patterns.

Example:

```text
ಹೇಗಿದ್ದೀಯ?

ಚೆನ್ನಾಗಿದ್ದೇನೆ. ನೀನು ಹೇಗಿದ್ದೀಯ?

ನಾನೂ ಚೆನ್ನಾಗಿದ್ದೇನೆ.
```

The model should not learn only formal literary Kannada.

It should also understand how Kannada is actually used conversationally.

---

# 15. Modern Kannada

Include:

* contemporary Kannada
* informal Kannada
* modern vocabulary
* technical vocabulary
* conversational language
* regional variation where appropriate
* legally usable social-style language

The goal is to avoid creating a model that only knows textbook Kannada.

---

# 16. Kannada-English Code Mixing

Real-world Kannada frequently contains English technical and everyday vocabulary.

Examples:

```text
ನಾಳೆ project submit ಮಾಡಬೇಕು.
```

```text
ಈ model ಅನ್ನು fine-tune ಮಾಡೋಣ.
```

```text
ನನಗೆ ಈ code ಅರ್ಥ ಆಗ್ತಿಲ್ಲ.
```

Code-mixing should therefore be represented intentionally in both training and evaluation data.

---

# 17. Native Kannada vs Machine-Translated Kannada

The project should distinguish between:

```text
native_kannada
translated_kannada
synthetic_kannada
conversation
code_mixed
```

Machine-translated Kannada should not automatically be treated as equivalent to naturally written Kannada.

Potential translation artifacts include:

* unnatural word order
* unnatural vocabulary
* English sentence structure
* repetitive constructions
* unnatural formality

Native-quality Kannada should therefore receive higher priority.

---

# 18. Unicode and Kannada Normalization

Kannada text can contain inconsistent Unicode representations.

The preprocessing pipeline should handle:

* Unicode normalization
* zero-width characters
* unnecessary whitespace
* repeated punctuation
* HTML artifacts
* encoding problems

Normalization must remain conservative.

We should not destroy meaningful Kannada linguistic information.

---

# 19. Data Quality

Data quality is more important than blindly maximizing dataset size.

A smaller dataset containing:

```text
high-quality Kannada
```

can be more useful than a larger dataset containing:

```text
scraped
+
duplicated
+
noisy
+
machine-translated
Kannada
```

Potential quality score:

```text
quality_score =
      language_score
    + readability_score
    + uniqueness_score
    + source_quality
    - spam_score
```

Low-quality examples can be removed or down-weighted.

---

# 20. Stage 5 — Kannada Continual Pretraining

## Objective

Continual pretraining teaches the pretrained model more Kannada while attempting to preserve its broader capabilities.

The model continues its causal language-model objective.

Conceptually:

```text
Kannada text
     ↓
predict next token
     ↓
calculate loss
     ↓
backpropagation
     ↓
update parameters
```

The objective is:

$$
P(x_t \mid x_1,x_2,\ldots,x_{t-1})
$$

Example:

```text
ಕರ್ನಾಟಕದ ರಾಜಧಾನಿ
        ↓
ಬೆಂಗಳೂರು
```

Continued pretraining is specifically used to steer existing language models toward new languages or domains. Unsloth's current documentation explicitly describes CPT as useful for learning new languages or domain-specific datasets.

---

# 21. Understanding the CPT Training Loop

Before relying on a high-level training framework, understand the fundamental loop:

```python
for batch in dataloader:

    outputs = model(**batch)

    loss = outputs.loss

    loss.backward()

    optimizer.step()

    optimizer.zero_grad()
```

Conceptually:

```text
Input Tokens
     ↓
Embedding
     ↓
Transformer
     ↓
Logits
     ↓
Cross Entropy Loss
     ↓
Gradient
     ↓
Optimizer
     ↓
Updated Weights
```

This is one of the most important learning objectives of KannadaSLM.

---

# 22. CPT Dataset

Initial target:

```text
20–50M Kannada tokens
```

This is an initial engineering target, not a fixed requirement.

The actual usable token count will be measured after preprocessing.

Potential mixture:

```text
80–90% Kannada
10–20% general / broader data
```

The exact ratio will be tested rather than assumed to be optimal.

---

# 23. CPT Pilot

Do not immediately consume the complete dataset.

Start small:

```text
100K tokens
      ↓
Train
      ↓
Evaluate

500K
      ↓
Train
      ↓
Evaluate

1M
      ↓
Evaluate

...
```

This teaches:

```text
training tokens
      vs
Kannada capability
```

and helps detect problems early.

---

# 24. Catastrophic Forgetting

Continual pretraining on only Kannada may affect some broader capabilities.

Therefore compare:

### Pure Kannada CPT

```text
100% Kannada
```

against:

### Mixed CPT

```text
Kannada
+
small amount of broader data
```

Evaluate:

* Kannada quality
* English quality
* general reasoning
* general knowledge
* instruction behavior

The objective is not simply maximum Kannada specialization.

It is:

```text
Strong Kannada
+
acceptable general capability
```

---

# 25. Stage 6 — Supervised Fine-Tuning

CPT and SFT serve different purposes.

### CPT

> Teach the model more Kannada language patterns.

### SFT

> Teach the model how to behave as a Kannada assistant.

Example:

```text
User:
ಬೆಂಗಳೂರು ಬಗ್ಗೆ ಮೂರು ವಾಕ್ಯಗಳಲ್ಲಿ ಹೇಳಿ.

Assistant:
ಬೆಂಗಳೂರು ಕರ್ನಾಟಕದ ರಾಜಧಾನಿ.
ಇದು ಭಾರತದ ಪ್ರಮುಖ ತಂತ್ರಜ್ಞಾನ ಕೇಂದ್ರಗಳಲ್ಲಿ ಒಂದಾಗಿದೆ.
ನಗರವು ತನ್ನ ಆಹಾರ ಮತ್ತು ಹವಾಮಾನಕ್ಕೂ ಪ್ರಸಿದ್ಧವಾಗಿದೆ.
```

SFT examples contain:

```text
instruction
input
response
```

or:

```text
user
assistant
user
assistant
```

---

# 26. Kannada SFT Dataset

Initial target:

```text
500–2,000 high-quality examples
```

Quality is more important than blindly maximizing the number.

Categories:

* general conversation
* question answering
* summarization
* translation
* explanation
* coding
* reasoning
* code-mixed conversation
* context retention
* persona / conversational behavior

---

# 27. Multi-Turn Conversation

Include examples such as:

```text
User:
ನನ್ನ ಹೆಸರು ಜಾನ್.

Assistant:
ಸರಿ, ಜಾನ್.

User:
ನನ್ನ ಹೆಸರು ಏನು?

Assistant:
ನಿಮ್ಮ ಹೆಸರು ಜಾನ್.
```

This specifically tests whether the model can maintain conversational context.

We should include:

* names
* previous facts
* preferences
* multi-turn questions
* corrections
* follow-up questions

---

# 28. Kannada SFT and Code Mixing

SFT should include natural code-mixed Kannada:

```text
ನಾಳೆ meeting ಎಷ್ಟು ಗಂಟೆಗೆ?
```

```text
ಈ Python code ಏನು ಮಾಡುತ್ತದೆ?
```

```text
ನನಗೆ ಈ problem ಅರ್ಥ ಆಗ್ತಿಲ್ಲ.
```

The objective is not to eliminate English words.

The objective is to make the model handle natural Kannada usage correctly.

---

# 29. Kannada-Native Reasoning

A major project goal is improving reasoning behavior in Kannada.

Example:

```text
ಪ್ರಶ್ನೆ:

ರಮೇಶ್ ಬಳಿ 10 ಮಾವಿನಹಣ್ಣುಗಳಿವೆ.
ಅವನು 3 ಹಣ್ಣುಗಳನ್ನು ಕೊಟ್ಟನು.
ಅವನ ಬಳಿ ಎಷ್ಟು ಉಳಿದವು?
```

Answer:

```text
10 - 3 = 7

ಆದ್ದರಿಂದ ರಮೇಶ್ ಬಳಿ 7 ಮಾವಿನಹಣ್ಣುಗಳು ಉಳಿದಿವೆ.
```

The goal is not simply:

```text
Kannada
   ↓
English reasoning
   ↓
Kannada
```

Instead, training should include reasoning demonstrations directly in Kannada.

We should be careful about claiming that this proves the model literally "thinks in Kannada."

The measurable objective is:

> **Better reasoning performance when the task is presented and answered in Kannada.**

---

# 30. Stage 7 — Preference Training

After SFT, multiple candidate responses can be compared.

Example:

```text
Prompt:
ಕನ್ನಡದಲ್ಲಿ ಮಳೆ ಬಗ್ಗೆ ಚಿಕ್ಕ ಕವಿತೆ ಬರೆಯಿರಿ.
```

Response A:

```text
Natural Kannada response
```

Response B:

```text
Awkward / unnatural Kannada
```

Preference:

```text
A > B
```

Potential methods:

* DPO
* ORPO
* related preference-optimization approaches

Potential improvements:

* helpfulness
* naturalness
* instruction following
* response style
* Kannada quality

This is a later stage, not an immediate requirement.

---

# 31. Stage 8 — Reasoning Training

Reasoning training comes after basic Kannada capability is stable.

Possible approaches:

* reasoning SFT
* GRPO
* RLVR
* synthetic reasoning data
* distillation from stronger reasoning models

Progression:

```text
Kannada Language Capability
          ↓
Kannada Instruction Following
          ↓
Reasoning
```

Reasoning should not be the first training objective.

---

# 32. Knowledge Distillation

A stronger teacher model can generate high-quality Kannada examples for the smaller model.

Architecture:

```text
              Teacher LLM
                   │
             Kannada prompts
                   │
                   ▼
           Teacher responses
                   │
                   ▼
              Filtering
                   │
                   ▼
             Training Data
                   │
                   ▼
              KannadaSLM
```

Possible teacher outputs:

* explanations
* reasoning examples
* QA
* conversations
* difficult Kannada problems
* code-mixed examples
* instruction-following examples

The student can learn from these through SFT or other distillation objectives.

Distillation should be introduced only after understanding ordinary SFT.

---

# 33. Stage 9 — RL / GRPO

RL is optional and late-stage.

Possible progression:

```text
Kannada SFT Model
       ↓
Reasoning Data
       ↓
Reward Function
       ↓
GRPO / RLVR
       ↓
Improved Reasoning
```

Potential reward components:

```text
Correctness
+
Format
+
Kannada quality
+
Reasoning validity
```

Current Unsloth documentation supports reinforcement-learning workflows including GRPO and related approaches.

But we will not start here.

The learning order is:

```text
CPT
 ↓
SFT
 ↓
Evaluation
 ↓
Reasoning
 ↓
Preference
 ↓
RL
```

---

# 34. LoRA / QLoRA

After understanding ordinary training, learn parameter-efficient fine-tuning.

Instead of updating every model parameter:

```text
Original Model
████████████████████
```

we train smaller adapter parameters:

```text
Original Model
      +
LoRA Adapter
      ↓
Adapted Model
```

QLoRA additionally uses quantization to reduce memory requirements.

Learning order:

```text
Understand full training
        ↓
Understand LoRA
        ↓
Implement LoRA
        ↓
Compare memory / speed
        ↓
Use Unsloth for optimization
```

Unsloth currently supports full fine-tuning, pretraining, 4-bit/8-bit/16-bit training and LoRA-style workflows.

---

# 35. Unsloth's Role

Unsloth is **not KannadaSLM**.

It is a training and optimization tool.

We use it to potentially:

* reduce VRAM usage
* accelerate training
* simplify training code
* run LoRA/QLoRA
* run continued pretraining
* run SFT
* experiment with RL
* save/deploy models

But we should understand the underlying process first.

The principle:

```text
Understand
    ↓
Implement
    ↓
Measure
    ↓
Optimize with Unsloth
```

rather than:

```text
Install Unsloth
    ↓
Copy notebook
    ↓
Train without understanding
```

---

# 36. Evaluation Architecture

Evaluation should not rely on one benchmark.

```text
                    KannadaSLM
                        │
          ┌─────────────┼──────────────┐
          │             │              │
          ▼             ▼              ▼
      Language      Instruction     Reasoning
      Evaluation    Evaluation      Evaluation
          │             │              │
          ▼             ▼              ▼
      Kannada QA     SFT Tasks       Math / Logic
      Grammar        Following       Multi-step
      Vocabulary     Chat            Reasoning
      Fluency        Formatting
```

---

# 37. Kannada Evaluation Categories

## Language Quality

Measure:

* grammar
* fluency
* vocabulary
* sentence structure
* morphology
* naturalness

## Instruction Following

Measure:

* following explicit instructions
* output formatting
* conciseness
* multi-turn behavior

## Conversation

Example:

```text
User:
ನನ್ನ ಹೆಸರು ಜಾನ್.

Assistant:
ಸರಿ, ಜಾನ್.

User:
ನನ್ನ ಹೆಸರು ಏನು?

Assistant:
ನಿಮ್ಮ ಹೆಸರು ಜಾನ್.
```

## Code Mixing

Example:

```text
ಈ Python code ಏನು ಮಾಡುತ್ತದೆ?
```

The model should naturally handle Kannada + English.

---

# 38. Kannada vs English Reasoning Evaluation

One of the most useful experiments is:

```text
Same reasoning problem
       │
       ├── English
       │
       └── Kannada
```

Measure:

* accuracy
* reasoning consistency
* response quality
* instruction following

Example:

```text
Before specialization:

English accuracy: 82%
Kannada accuracy: 61%
```

After Kannada specialization:

```text
English accuracy: 80%
Kannada accuracy: 75%
```

The exact numbers above are only examples.

The actual evaluation must use measured results.

The objective is to determine whether Kannada specialization improves **reasoning performance**, not merely Kannada fluency.

---

# 39. Permanent Evaluation Set

Create:

```text
data/evaluation/
evaluations/eval_v1.json
```

Never train on this evaluation set.

Categories:

```text
1. Basic Kannada
2. Grammar
3. Vocabulary
4. Reading comprehension
5. Question answering
6. Conversation
7. Code mixing
8. Summarization
9. Translation
10. Reasoning
11. Mathematics
12. Context retention
```

Every model version must run against the same core evaluation set.

---

# 40. Model Versions

Maintain clear model versions:

```text
M0 = Qwen2.5-0.5B Base

M1 = Qwen2.5-0.5B + Kannada CPT

M2 = M1 + Kannada SFT

M3 = M2 + Preference / Alignment

M4 = M2/M3 + Reasoning / Distillation

M5 = Final KannadaSLM
```

Also keep:

```text
Qwen2.5-0.5B-Instruct
```

as an external comparison baseline.

This is useful for understanding how our training compares against a model that already received instruction post-training.

---

# 41. Controlled Learning Experiments

Although this is not the identity of the project, controlled comparisons are extremely useful.

Possible models:

```text
A = Base

B = Base + SFT

C = Base + CPT

D = Base + CPT + SFT
```

Questions:

```text
What does CPT add?

What does SFT add?

Does CPT help SFT?

Does SFT compensate for weak Kannada?

Does CPT improve reasoning or mainly fluency?
```

These are **learning and experiment questions**, not the project's formal identity.

---

# 42. Data / Training / Evaluation Separation

The project must maintain strict separation:

```text
Training Data
     │
     ├── CPT
     └── SFT
     
Evaluation Data
     │
     └── NEVER TRAINED ON
```

No accidental evaluation-set leakage.

---

# 43. Experiment Tracking

Every training experiment should record:

```text
Experiment ID
Base model
Dataset version
Dataset size
Token count
Tokenizer
Sequence length
Learning rate
Batch size
Gradient accumulation
Number of epochs / steps
GPU
Training method
Checkpoint
Evaluation results
```

Example:

```text
Experiment: CPT-001

Model: Qwen2.5-0.5B
Dataset: Kannada-CPT-v1
Tokens: 50M
Sequence Length: 2048
Learning Rate: ...
Batch Size: ...
Method: Full / LoRA
GPU: RTX 6000 Ada
```

This makes experiments reproducible.

---

# 44. Checkpoint Strategy

During training:

```text
Training
   │
   ├── checkpoint-1000
   ├── checkpoint-2000
   ├── checkpoint-3000
   └── final
```

Evaluate checkpoints where practical.

Do not automatically assume the final checkpoint is the best model.

Model selection should consider:

```text
Kannada Quality
+
Instruction Following
+
Reasoning
+
General Capability
```

---

# 45. Metrics

## Language-model metrics

* training loss
* validation loss
* perplexity

## Kannada capability

Evaluate:

* fluency
* grammar
* vocabulary
* naturalness
* correctness

## Instruction behavior

Evaluate:

* task completion
* format following
* context retention
* multi-turn behavior

## Reasoning

Evaluate:

* accuracy
* consistency
* mathematical correctness
* multi-step reasoning

Automated metrics should be supplemented by human evaluation where appropriate.

---

# 46. Human Evaluation

Create a simple 1–5 scale:

```text
1 = terrible
2 = poor
3 = acceptable
4 = good
5 = excellent
```

Evaluate:

* Kannada fluency
* grammar
* naturalness
* correctness
* helpfulness
* instruction following
* reasoning quality
* conversation quality

Human evaluation should use blinded model outputs where practical.

---

# 47. Project Repository

```text
KannadaSLM/
│
├── README.md
├── environment.yml
├── requirements.txt
│
├── data/
│   ├── raw/
│   ├── cleaned/
│   ├── deduplicated/
│   ├── cpt/
│   ├── sft/
│   ├── preference/
│   └── evaluation/
│
├── scripts/
│   ├── baseline.py
│   ├── tokenizer_analysis.py
│   ├── download_data.py
│   ├── clean_data.py
│   ├── filter_data.py
│   ├── deduplicate.py
│   ├── prepare_cpt.py
│   ├── continual_pretrain.py
│   ├── evaluate_cpt.py
│   ├── prepare_sft.py
│   ├── sft.py
│   ├── preference_train.py
│   ├── reasoning_train.py
│   └── evaluate.py
│
├── configs/
│   ├── cpt.yaml
│   ├── sft.yaml
│   ├── reasoning.yaml
│   └── evaluation.yaml
│
├── checkpoints/
│
├── models/
│   ├── base/
│   ├── cpt/
│   ├── sft/
│   ├── reasoning/
│   └── final/
│
├── outputs/
│
├── evaluations/
│
├── logs/
│
└── notebooks/
    ├── data_analysis.ipynb
    ├── tokenizer_analysis.ipynb
    └── evaluation.ipynb
```

---

# 48. Training Scripts vs Notebooks

Notebooks should be used for:

* dataset inspection
* visualization
* tokenizer experiments
* quick tests
* evaluation analysis

Actual training should preferably use Python scripts:

```text
continual_pretrain.py
sft.py
reasoning_train.py
evaluate.py
```

This makes experiments reproducible.

---

# 49. Model Optimization

Once the model works, optimize inference.

Potential techniques:

* quantization
* LoRA adapters
* QLoRA
* KV-cache optimization
* efficient attention
* model compression
* weight merging where appropriate
* optimized inference engines

The final goal:

```text
High Kannada capability
+
Small model size
+
Low latency
+
Low memory
```

---

# 50. Voice Architecture

If KannadaSLM eventually becomes a voice assistant:

```text
             User Speech
                  │
                  ▼
          ┌───────────────┐
          │  Kannada ASR  │
          └───────┬───────┘
                  │
                  ▼
             Kannada Text
                  │
                  ▼
          ┌───────────────┐
          │  KannadaSLM   │
          │ Understanding │
          │ + Reasoning   │
          └───────┬───────┘
                  │
                  ▼
           Kannada Response
                  │
                  ▼
          ┌───────────────┐
          │  Kannada TTS  │
          └───────┬───────┘
                  │
                  ▼
             User Speech
```

The system is:

```text
ASR → KannadaSLM → TTS
```

The SLM itself remains independent of the speech system.

---

# 51. Production Architecture

Eventually:

```text
                    User
                     │
                     ▼
              ┌──────────────┐
              │ Voice / Text │
              └──────┬───────┘
                     │
                     ▼
             ┌──────────────────┐
             │ Input Processing │
             └────────┬─────────┘
                      │
                      ▼
             ┌──────────────────┐
             │   KannadaSLM     │
             │                  │
             │ Understanding    │
             │ Reasoning        │
             │ Generation       │
             └────────┬─────────┘
                      │
                      ▼
             ┌──────────────────┐
             │ Safety / Output  │
             │ Processing       │
             └────────┬─────────┘
                      │
                      ▼
                    User
```

Voice:

```text
ASR → KannadaSLM → TTS
```

---

# 52. Learning & Experiment Questions

These replace the old formal "research questions" framing.

The questions we investigate while building are:

### 1. What does CPT actually change?

Does it improve:

* Kannada fluency?
* vocabulary?
* grammar?
* comprehension?
* reasoning?

### 2. What does SFT add after CPT?

Does it improve:

* instruction following?
* conversation?
* context retention?
* response quality?

### 3. How much Kannada data is enough?

Measure:

```text
training tokens
        vs
Kannada performance
```

### 4. Does Kannada specialization improve reasoning?

Compare:

```text
English reasoning
vs
Kannada reasoning
```

before and after specialization.

### 5. Does Kannada CPT cause forgetting?

Compare:

```text
pure Kannada CPT
vs
mixed CPT
```

### 6. How does LoRA differ from full training?

Measure:

* memory
* training speed
* model quality
* parameter count

### 7. Can distillation improve reasoning?

Compare:

```text
SFT only
vs
SFT + teacher-generated reasoning
```

### 8. What does preference optimization actually change?

Measure:

* helpfulness
* naturalness
* instruction following
* Kannada style

These questions help us learn while building KannadaSLM.

---

# 53. Success Criteria

KannadaSLM should eventually demonstrate measurable improvement in:

* Kannada fluency
* Kannada grammar
* Kannada vocabulary
* Kannada comprehension
* Kannada conversation
* Kannada instruction following
* context retention
* Kannada-English code mixing
* Kannada reasoning
* response naturalness

while retaining acceptable broader language capability.

Success does **not** mean that the model becomes universally intelligent.

The objective is a useful, compact model with substantially improved Kannada capability.

---

# 54. Final Development Architecture

The complete model-development pipeline is:

```text
                  Qwen2.5-0.5B Base
                           │
                           ▼
                Baseline + Tokenizer
                           │
                           ▼
                   Kannada Data
                           │
                           ▼
                 Data Quality Pipeline
                           │
                           ▼
             Kannada Continual Pretraining
                           │
                           ▼
                      Kannada SFT
                           │
                           ▼
                Preference Optimization
                           │
                           ▼
                 Reasoning / Distillation
                           │
                           ▼
                      Evaluation
                           │
                           ▼
                     Optimization
                           │
                           ▼
                     KannadaSLM
```

---

# 55. Complete KannadaSLM Ecosystem

```text
                         ┌─────────────────┐
                         │      User       │
                         └────────┬────────┘
                                  │
                         Text / Speech
                                  │
                  ┌───────────────┴───────────────┐
                  │                               │
                  ▼                               ▼
            ┌──────────┐                    ┌──────────┐
            │ Kannada  │                    │ Kannada  │
            │   ASR    │                    │   Text   │
            └────┬─────┘                    └────┬─────┘
                 │                               │
                 └──────────────┬────────────────┘
                                │
                                ▼
                     ┌─────────────────────┐
                     │   KannadaSLM Core   │
                     │                     │
                     │ Kannada             │
                     │ Understanding       │
                     │                     │
                     │ Conversation        │
                     │                     │
                     │ Reasoning           │
                     │                     │
                     │ Generation          │
                     └──────────┬──────────┘
                                │
                                ▼
                     ┌─────────────────────┐
                     │ Response Processing │
                     └──────────┬──────────┘
                                │
                              Kannada
                                │
                                ▼
                     ┌─────────────────────┐
                     │    Kannada TTS      │
                     └──────────┬──────────┘
                                │
                                ▼
                              User
```

Underlying development:

```text
                  Base Model
                       │
                       ▼
                 Kannada Data
                       │
                       ▼
              Data Engineering
                       │
                       ▼
          Kannada Continual Pretraining
                       │
                       ▼
                  Kannada SFT
                       │
                       ▼
             Preference Training
                       │
                       ▼
            Reasoning / Distillation
                       │
                       ▼
                  Evaluation
                       │
                       ▼
                KannadaSLM
                       │
                 ┌─────┴─────┐
                 ▼           ▼
                Text        Voice
                             │
                       ASR → SLM → TTS
```

---

# 56. Development Roadmap

## Phase 1 — Environment

* Configure VS Code
* Activate Conda environment
* Verify Python
* Verify PyTorch
* Verify CUDA
* Verify RTX 6000 Ada
* Install required training libraries

---

## Phase 2 — Learn the Base Model

* Download Qwen2.5-0.5B Base
* Load tokenizer
* Load model
* Run inference
* Understand tokenization
* Inspect model architecture
* Test Kannada
* Test English
* Test code mixing
* Build baseline evaluation set

---

## Phase 3 — Kannada Data

* Identify legally usable Kannada sources
* Collect data
* Normalize Unicode
* Detect language
* Remove corruption
* Deduplicate
* Filter spam
* Score quality
* Split train/validation
* Build CPT dataset
* Build SFT dataset

---

## Phase 4 — Continual Pretraining

* Understand causal LM objective
* Understand loss
* Run tiny CPT experiment
* Validate training loss
* Evaluate Kannada
* Compare checkpoints
* Increase dataset size
* Test pure Kannada vs mixed data

---

## Phase 5 — SFT

* Build high-quality Kannada instruction dataset
* Build conversation dataset
* Add code-mixed examples
* Add context-retention examples
* Fine-tune model
* Evaluate instruction following
* Evaluate conversation

---

## Phase 6 — Preference Optimization

* Build preference examples
* Compare candidate responses
* Learn DPO / related methods
* Train preference model where appropriate
* Evaluate naturalness and helpfulness

---

## Phase 7 — Reasoning

* Build Kannada reasoning data
* Generate teacher examples
* Filter reasoning examples
* Distill from stronger models
* Run reasoning SFT
* Evaluate Kannada vs English reasoning
* Optional RLVR / GRPO

---

## Phase 8 — Optimization

* Learn LoRA
* Learn QLoRA
* Compare full training vs adapters
* Quantize model
* Measure latency
* Measure memory
* Test local inference

---

## Phase 9 — Voice

* Kannada ASR
* KannadaSLM integration
* Kannada TTS
* End-to-end speech pipeline
* Latency optimization

---

# 57. Immediate Next Step

Do **not** start with:

```text
RLHF
GRPO
DPO
Voice
Large-scale training
```

The immediate sequence is:

```text
1. Environment
       ↓
2. Qwen2.5-0.5B Base
       ↓
3. Baseline Kannada Evaluation
       ↓
4. Tokenizer Analysis
       ↓
5. Kannada Dataset
       ↓
6. Small CPT Experiment
       ↓
7. Evaluate
       ↓
8. Scale CPT
       ↓
9. Kannada SFT
       ↓
10. Evaluate
       ↓
11. Reasoning / Distillation
       ↓
12. Preference / RL
       ↓
13. Optimization
       ↓
14. Voice
```

The **first technical milestone** is:

> **Get the Conda + PyTorch + CUDA environment working, load Qwen2.5-0.5B Base, and establish the model's Kannada baseline.**

Only after we see what the base model actually does in Kannada should we decide how aggressively to train it.

---

# 58. Final Project Definition

**KannadaSLM is a build-and-learn project for creating a compact Kannada-focused language model by progressively adapting a pretrained model through Kannada continual pretraining, supervised fine-tuning, preference/reasoning training, and optimization.**

The project simultaneously teaches the underlying concepts required to understand modern LLMs:

```text
Transformer
   ↓
Tokenizer
   ↓
Causal LM
   ↓
Pretraining
   ↓
Continual Pretraining
   ↓
SFT
   ↓
LoRA / QLoRA
   ↓
Preference Optimization
   ↓
Reasoning
   ↓
Distillation
   ↓
RL / GRPO
   ↓
Inference Optimization
   ↓
Deployment
```

The end result is not merely a fine-tuned checkpoint.

It is:

```text
                    KannadaSLM
                       │
          ┌────────────┴────────────┐
          │                         │
        BUILD                     LEARN
          │                         │
          ▼                         ▼
  Kannada-focused SLM       Understand LLM training
          │                         │
          └────────────┬────────────┘
                       ▼
              A complete hands-on
               LLM learning project
```
