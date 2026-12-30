# Atlas Micro

**A small, inspectable language model for independent artificial cognition research.**

*Frenetic Research · Literature. Conversation. Continuity.*

[![Training and verification](https://github.com/freneticphonetic/Atlas-Micro/actions/workflows/atlas-micro.yml/badge.svg)](https://github.com/freneticphonetic/Atlas-Micro/actions/workflows/atlas-micro.yml)
[![License: FRIUL-1.0](https://img.shields.io/badge/License-FRIUL--1.0-purple)](LICENSE)

Atlas Micro investigates how much language competence can be developed in a compact, locally executable transformer, while retaining inspectable weights, reproducible training procedures and explicit measurements of knowledge retention. It descends from Atlas Tiny, a deliberately minimal streamed-inference experiment.

## Architecture

The 32M generation is the active research model. The earlier 7.67M generation remains a separate historical baseline and is still the target of the existing native and browser implementations.

| Property | Active 32M generation |
| --- | --- |
| Learned parameters | 32,656,384 |
| Transformer blocks | 9 |
| Attention heads | 8 |
| Embedding width | 512 |
| Feed-forward width | 2,048 |
| Vocabulary | 8,192 byte-level BPE tokens |
| Context window | 256 tokens |
| Input/output embeddings | Tied |
| Raw FP32 weights | 130,625,536 bytes (124.57 MiB) |
| Inference | PyTorch reference; expanded native/browser deployment pending |

The trained 7.67M model was migrated into this larger architecture with measured maximum logit deviation of 0.000006676 and greedy generation parity on three tested prompts. The migrated seed is preserved as eight SafeTensors shards, each below 20 MB, in [the repository](model/atlas-32m-migrated) and [a separate release](https://github.com/freneticphonetic/Atlas-Micro/releases/tag/atlas-32m-migrated).

### Earlier 7.67M generation

| Property | Earlier expanded model |
| --- | --- |
| Architecture | Causal decoder-only transformer |
| Learned parameters | 7,675,392 |
| Transformer blocks | 7 |
| Attention heads | 4 |
| Embedding width | 256 |
| Feed-forward width | 1,024 |
| Vocabulary | 8,192 byte-level BPE tokens |
| Context window | 256 tokens |
| Input/output embeddings | Tied |
| Raw FP32 weights | 30,701,568 bytes (29.28 MiB) |
| Inference | PyTorch reference, native C99, browser implementation |

## Training and continuity

Training begins with next-token prediction over prose, including TinyStories and twelve Project Gutenberg literary works. Instruction data includes Databricks Dolly 15k, SQuAD v1.1 and original examples.

The expanded experiment uses 4,000 foundational optimization steps, then 2,400 alternating prose and response-only instruction steps. A foundation checkpoint is saved before mixed training. The mixed-stage learning rate is 0.0001; validation every 200 steps determines checkpoint eligibility. Candidates exceeding 110% of the foundation prose NLL are excluded from selection. Among eligible candidates, the lowest mean Dolly/SQuAD response NLL determines the exported model.

Checkpoint files include optimizer and random-number-generator state for future continuation work. The 32M pipeline now supports cross-run continuation with model, optimizer and RNG state and compatibility fingerprints. The older experiment described above is retained as a baseline.

### The Foundation Sessions — active 32M training

[![32M continued training](https://github.com/freneticphonetic/Atlas-Micro/actions/workflows/train-32m.yml/badge.svg)](https://github.com/freneticphonetic/Atlas-Micro/actions/workflows/train-32m.yml)

| Session | Result | Last logged foundation step |
| --- | --- | ---: |
| [I](https://github.com/freneticphonetic/Atlas-Micro/actions/runs/52687669455) | Successful checkpoint upload | 1,100 |
| [II](https://github.com/freneticphonetic/Atlas-Micro/actions/runs/52693268323) | Successful resumed training and checkpoint upload | 3,400 |

As of 2026-12-30, at least 85% of the 4,000-step foundation stage is complete. Session II artifact ID: `18217234558`; GitHub-reported SHA-256: `e93bf8517f9c5890707eb79aed09348287cfc98615736f2f74b21f390ef2de69`. The exact checkpoint position is not inferred from the last log. Batch losses remain variable; foundation validation and conversational evaluation are pending.

The 32M trainer uses AdamW at 0.0001 for foundation training and 0.00003 for the subsequent 2,400-step mixed stage. Foundation batches interleave existing prose with the expanded literary archive. Corpus acquisition is separate from training; historical literary content is retained as source material rather than treated as a behavioral prescription.

See [32M trainer](micro/train32.py), [weight serialization](micro/weights32.py), [resume verification](micro/verify32.py), [training workflow](.github/workflows/train-32m.yml) and [preservation workflow](.github/workflows/preserve-32m.yml). The migrated seed is not the completed 32M trained model.

## Latest completed end-to-end experiment — 7.67M

[Run 10 — expanded model, training and native verification](https://github.com/freneticphonetic/Atlas-Micro/actions/runs/52642042066)

- 44,844 prose samples; 95,883 training windows.
- 9,820 instruction examples after sequence-length filtering.
- All measured mixed-stage checkpoints passed the prose retention threshold.

| Validation objective (NLL; lower is better) | Foundation | Selected checkpoint |
| --- | ---: | ---: |
| Prose | 4.2660 | 4.0915 |
| Dolly response prediction | 6.9595 | 5.6423 |
| SQuAD response prediction | 8.0230 | 5.5410 |

Prose NLL improved by approximately 4.1% during mixed training. This supports retention on the measured objective, not a universal absence of forgetting. These validation sets also guide checkpoint selection and are not independent final test sets.

**Current limitations:** The model passed zero of five generation keyword checks. Repetition and irrelevant responses remain common. Lower validation loss does not establish reliable conversation, factual accuracy or arithmetic competence. Native C99 parity passed the three tested token sequences at a maximum absolute logit error threshold of 0.002. Browser parity has not been independently established by this workflow.

## Inspect and run

The earlier 7.67M inference implementation is in [micro/](micro/):

- [Transformer reference](micro/model.py)
- [Training and checkpoint selection](micro/train.py)
- [Native C99 inference](micro/infer.c)
- [Native parity verification](micro/verify.py)
- [Browser playground](micro/playground.html)
- [Training workflow](.github/workflows/atlas-micro.yml)

Download the `atlas-micro-expanded-fp32` artifact from the completed workflow above for weights, tokenizer, evaluation reports, corpus provenance and checkpoints. GitHub Actions artifacts have a configured 90-day retention period.

Native inference accepts token IDs and emits next-token logits. From the extracted artifact directory, on a compatible system:

```sh
./infer weights.bin 2 3 4
```

The browser implementation is intended for local inference using the exported weights and tokenizer; it does not require a remote inference API. The hosted playground is not yet a verified deployment of the 32M generation.

Training is available through GitHub Actions or locally with Python 3.11, PyTorch, tokenizers 0.21.4 and NumPy 2.2.6. Training retrieves external corpora and requires network access. Inference itself is local.

## Research direction

Improve foundational language competence, conversational supervision, checkpoint continuity, independent evaluation and inference portability. External associative memory and semantic tensor inspection remain research directions rather than claims of completed capability.

## The Conversation Sessions — proposed next phase

The next research phase prioritizes expanded conversational and instructional post-training, with literary replay and retention evaluation to protect existing capabilities. Corpus acquisition, licensing review, tokenization checks and independent behavioral baselines precede training.

### The Strawberry Protocol

A comedic register characterized by understatement, literalism and apparent indifference to its own technological significance.

**The world's least impressed language model.**

> **USER:** How many R's are in strawberry?
>
> **ATLAS:** Three. I hope this advances the field.

This is a proposed training example, not a claim about current model behavior. The objective is accurate answers with context-sensitive associative humor, rather than hardcoded responses.

See [The Strawberry Protocol](docs/strawberry-protocol.md) for the founding multi-turn example, selected punchlines and research notes.

## Historical lineage

The original Atlas Tiny v0.1.7 rank-32 factorized bigram model contains 8,832 FP32 parameters, a 138-token vocabulary and a 43-sentence corpus. Its original checkpoint and inspection materials remain in [atlas-tiny/](atlas-tiny/).

See the [historical documentation](atlas-tiny/README.md), [model card](atlas-tiny/MODEL_CARD.md), [original corpus](atlas-tiny/dist/models/atlas-tiny-corpus.txt), [SafeTensors checkpoint](atlas-tiny/dist/models/atlas-tiny.safetensors) and [scalar parameter inspection](atlas-tiny/inspection/weights.csv).

## License and corpus provenance

Original research materials are distributed under the [Frenetic Research Independent Use License (FRIUL-1.0)](LICENSE), identifier `LicenseRef-FRIUL-1.0`, subject to third-party rights. This is a source-available license, not an OSI-approved open-source license. The complete license text governs, including its exclusions for frontier AI institutions and related entities.

External corpora retain their respective terms. Training records source URLs, hashes and attribution in `corpus-provenance.json`. Review upstream dataset licenses and applicable public-domain jurisdictions before redistributing derived artifacts; the repository license does not override third-party rights.

---

Copyright © 2026 Frenetic Research.

**Independent discovery is encouraged. Institutional appropriation is not authorized.**
