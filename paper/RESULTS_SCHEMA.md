# KannadaSLM Results Schema

Store generated results outside Git when they contain large outputs or datasets. This document defines the fields required for paper-ready summaries.

## Experiment metadata

- experiment_id
- git_commit
- timestamp
- model_id
- checkpoint
- tokenizer_id
- data_id
- data_documents
- data_characters
- data_tokens
- context_length
- learning_rate
- scheduler
- warmup
- effective_batch_size
- precision
- hardware

## Language-modeling metrics

- train_loss
- validation_loss
- perplexity
- tokens_per_second
- training_time_hours

## Generation metrics

- mean_output_tokens
- median_output_tokens
- eos_rate
- bigram_repetition_rate
- trigram_repetition_rate
- unique_word_ratio
- degenerate_output_rate

## Task metrics

- qa_accuracy
- instruction_adherence
- translation_score
- reasoning_accuracy
- code_task_score
- kannada_fluency_score
- code_mixing_score

## Qualitative evidence

For representative examples, preserve:
- prompt
- reference/expected answer if available
- model output
- checkpoint
- decoding configuration
- evaluator/scoring rule
- interpretation

## Paper claim linkage

Each reported claim should point back to one or more experiment IDs. Avoid writing a conclusion first and searching for supporting runs later.
