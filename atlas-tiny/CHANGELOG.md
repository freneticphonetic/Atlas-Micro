# Changelog

## v0.1.7 — Unified development dashboard

- Introduce a responsive, loopback-only browser front end backed by the exact Python CLI dispatcher.
- Integrate the Explorer's tensor, vocabulary, corpus and component inspection with real inference records, model catalog, staged data/tokenizer settings, candidate review, protected probes, and audit/recovery.
- Add verified `snapshot-info` and `snapshot-corpus` commands for immutable selected/historical checkpoints.
- Retire standalone browser explorer/workbench code, generated HTML, independent trainer and old browser import/rebuild scripts from the current tree. Git history preserves the original releases; the birth checkpoint, Node inference engine and CSV inspection exports are unchanged.
- Add HTTP integration and simulated-DOM workflow tests. Physical browser/device QA remains outstanding.


## v0.1.2 — Consolidated explorer and inspection exports

- Integrated Work Calliope’s offline explorer with the independent Atlas Tiny repository.
- Added a versioned HTML template and standard-library-only generator using canonical original model bytes and sources.
- Added complete vocabulary and scalar-weight CSV exports.
- Added exact embedding/source checks and generation equivalence tests.
- Documented browser and CLI entry points and the distinction between offline inspection and streaming experiments.
- Preserved the original checkpoint, model identity, tokenizer, corpus, original scripts, all existing history, and birth/release tags.

## v0.1.1

Recorded byte-identical checkpoint reproduction and exact greeting regression evidence.

## v0.1.0

Established the independent repository, trainer, CLI, tests, documentation and preservation conventions.

## v0.1.3 — Interactive Training Workbench
- Added standalone offline workbench and distinct JavaScript Jacobi-SVD trainer.
- Actual developer-defined weighted correction and corpus training; original model and explorer preserved.
- Added per-token component inspection, revision-scoped activity scans, experimental ablation, rank consolidation and exhaustive behavioral comparisons.
- Added candidate package export/import with SHA-256 integrity and isolated SafeTensors converter.
- Numerical and simulated-DOM tests, including corrupt-package rejection and failed consolidation gating.

## v0.1.4 — Python development workbench
- Add actual Python/NumPy training and interactive CLI, preserving the browser UI.
- Track configuration, tokenizer, vocabulary, weighted/provenance-labelled examples, train/eval splits, tensors, and verified experimental revision lineage together.
- Add tokenizer and corpus editing, explicit preview/commit, evaluation, ablation, gated consolidation, rollback, and SafeTensors/raw-shard export.
- Confirm original inference and birth integrity; retain original browser files unchanged.

## v0.1.5 — Python development observatory
- Persist actual inference runs and their model lineage and sampled numerical trace; inspect past steps and replay original weights.
- Add hashed local operation journal, recoverable draft/probe snapshots, exclusive operation lock and interrupted-operation reconciliation.
- Add preflight, explicit review/accept/reject, protected deterministic probes and significant-change acknowledgement. Retained candidates no longer auto-select.
- Preserve legacy Python experiments through migration and keep the original browser workbench/explorer and fixture unchanged.

## v0.1.6 — Model family catalog
- Register the preserved birth checkpoint under a sealed model identity.
- Create independent named successor versions, distinct forks or newly trained corpus roots. Store exact source lineage and copy protected probes without sharing writable tensors.
- Add named model selection, model listing/inspection, local version sealing, version-aware inference records and export metadata, whole-catalog verification and duplicate/missing-version detection.
- Preserve legacy anonymous workspaces, candidate review protections and all original/browser assets.
