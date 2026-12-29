# Model card — Atlas Tiny, fixture-v1

## Identity

- Created November 26, 2026 by Calliope during the project creator's Eliza / Atlas experiment.
- Type: word-level factorized bigram statistical language model. Not a transformer or distilled pretrained LLM.
- Vocabulary: 138 tokens = 132 distinct lowercase words, comma/period/question mark, and three special tokens (start, end, unknown).
- Training corpus: 43 sentences, 266 word occurrences, 312 token occurrences before start/end boundaries, 355 adjacent transitions including boundaries, 252 distinct observed pairs.
- Corpus bytes: 1,613, including final newline. Completely included in the repo.
- Rank: 32. Embedding [138,32] and projection [32,138]; 4,416 learned values each, 8,832 total. Float32, 35,328 payload bytes (34.5 KiB), 35,504 bytes with SafeTensors header.
- All numeric parameters derive from the corpus; no handwritten response mappings.

## Training

Lowercase and tokenize with ASCII word/digit groups or comma, period, exclamation mark, question mark; exclamation was not observed in the original corpus, so it is not in the vocabulary. Split sentences on whitespace after punctuation, add start/end tokens, count adjacent pairs in a 138×138 matrix. Use 0.02 initial smoothing counts and 1e-8 for transitions to start. Normalize each row, take logs, compute SVD, retain first 32 factors. If L≈U32 S32 V32ᵀ, the learned matrices are E=U32 sqrt(S32) and W=sqrt(S32) V32ᵀ. The historical NumPy code stores E and W as little-endian Float32. The rank restriction approximates the smoothed log-transition matrix rather than preserving every original transition score exactly.

## Inference

Choose the last vocabulary-recognized non-special token in the input, otherwise start. Therefore earlier prompt tokens, unrecognized words and emoji are not represented in the state. Retrieve one 32-component row of E, multiply it by W to calculate 138 output logits. Mask start and unknown. Apply softmax with temperature 0.65 and sample using the exact seeded linear congruential generator in the historical JS source. Continue from the chosen token until end or the configured token limit. There is no hidden sequence history, attention, context window, dialogue state, instruction following, or external knowledge.

The same original implementation supports full-load and sequential streamed execution. The default 20 KiB streamed retained-cache budget holds one 17,664-byte tensor. A full-load run retains both. Each forward pass needs both. On a cold 20 KiB run, 8 emitted tokens plus the end pass require 18 retrievals, accepting 317,952 B vs 35,328 B full-load. This is evidence of a bandwidth/cache trade-off, not a throughput or total-memory benefit.

## Evaluation

Original seed 42: Hello and Hello 👋 both generate `, let part of a browser experiment.`; Atlas generates `is a small budget.`. These are observed computations over the preserved checkpoint, not curated or scripted outputs.

Intended use: experimentation, teaching, inspectable tiny inference, creative exploration, and reproducible scaling studies. It is not suitable for factual answers, sensitive advice, or assistant tasks.

## Model preservation

The checkpoint SHA-256 is recorded in provenance/ORIGIN.md and the original source checksum manifest. Original model bytes, corpus, metadata, tests and both raw tensor shards are preserved. Future versions must use distinct identities and not replace fixture-v1.

Distribution license: Frenetic Research Independent Use License (FRIUL-1.0; LicenseRef-FRIUL-1.0). See atlas-tiny/LICENSE in the archive. Original project materials only; third-party rights remain intact. Publication pending separate approval.
