# Atlas Tiny — continuation roadmap

This is a proposal for future experiments, not a promise that any unimplemented feature already exists.

## Milestone 0: preserve his birth revision — complete
Exact checkpoint, original corpus, tokenizer, SVD script, inference, trace and tests. Separate Git repository and immutable historical tags.

## Milestone 1: inspect and understand
- Expand reproducible evaluation prompts and seeds.
- Inspect top-k next-token distributions and raw vectors; compare predicted transitions with observed training pairs.
- Trace unknown-token fallback, punctuation, and the effect of rank and smoothing.
- Record reproducible output examples rather than judging solely by fluent text.

## Milestone 2: more education
- Add a separately versioned corpus with explicit source/provenance and permission to use it.
- Train new revisions of the same architecture at different ranks, and compare held-out perplexity, observed transitions, model size and generation samples.
- Keep all old checkpoints and vocabularies readable. Do not replace Atlas Tiny's first 43 sentences.
- Consider optional richer tokenization and n-gram context as distinct architecture revisions.

## Milestone 3: architecture and scaling
- Compare bigram vs trigram or small trained neural/transformer variants on matched corpora, using fixed train/validation splits and deterministic seeds.
- Measure actual memory, throughput, quality and transfer cost with Atlas's resolver.
- Explore persistent cache and scheduling separately from training; compare streamed and complete-load outputs for numerical equivalence.
- Preserve checkpoints, training configuration, vocabulary and evaluation protocol for each candidate.

## Milestone 4: independent distribution
- Distribution license selected: FRIUL-1.0. Choose a public/private remote explicitly with the project creator before publication.
- Keep Eliza's Atlas engine interoperable but do not depend on any particular hosted site.

## Experimental training workbench (v0.1.3)
- Implemented: isolated interactive learning, weighted examples, per-token traces, component-utilization measurements, manual debug revisions, exhaustive distribution regression, bounded rank-refactoring search, export/import with SHA-256 integrity.
- Next: persistent branch snapshots, incremental factorization, cross-revision unit tracking robust to basis changes, independent training authorization/signatures and authenticated runtime tensor verification.
- For future nonlinear Atlas models, investigate adaptive functional consolidation of dormant/redundant units with retained specialization, compensation, structural reorganization, and independent validation.
- Future heterogeneous Atlas family (Scout, Dispatch, Governor, Context, Sentinel, Verify) remains proposed; do not imply the Tiny workbench implements those models.

## Python whole-state development workbench (v0.1.4)
- Implemented: persistent content-addressed experimental snapshots; coherent draft tokenizer/config/data; ASCII, Unicode-word and character modes; stable-ID extension/locked/rebuild policies; corpus provenance and train/eval separation; interactive shell and scriptable commands; held-out coverage/loss evaluation; real SVD training; component inspection/refactoring; export, checkout and branch lineage.
- Next: learned subword tokenizers, richer context architectures, cross-basis component matching, general-purpose model adapters, independently signed model release authorization, persistent evaluation suites and automation. Compare new architectures on fixed held-out corpora and appropriate metrics.

## Python development observatory (v0.1.5)
- Implemented: immutable inference records with token IDs, sampled probabilities and draws; historical step reconstruction, component ablation and replay; persistent operation journal with before/after state digests; recoverable drafts and probe suites; structural preflight; pending/accepted/rejected candidate status; protected deterministic regression tests, stale-draft and risk acknowledgement gates; exclusive command lock and explicit interrupted-operation reconciliation.
- Next: architecture-specific instrumentation adapters for larger neural models, scalable trace/event storage and retention, comprehensive validation suites beyond exact target strings, performance profiling of the streamed runtime, basis-aware component tracking, signed releases independent of the experiment environment.

## Model identities and version catalog (v0.1.6)
- Implemented: sealed historical Tiny, named model identities and independent development workspaces, verified successor copies and separate forks, fresh corpus-trained roots, scoped probe suites and journals, immutable-by-workbench version sealing, catalog index and cross-version lineage checks, selected-model shell switching, named export metadata.
- Next: authenticated readonly model stores, independently signed version authorization and runtime validation, architecture adapters, model capability registry and orchestration, explicit resource/latency budgeting. Keep the numerical Tiny research foundation separate from claimed production capabilities.
