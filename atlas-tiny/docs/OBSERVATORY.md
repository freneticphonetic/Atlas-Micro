# Atlas Tiny development observatory — v0.1.5

The Python workbench integrates model inference, debugging, training, data,
tokenizer and revision operations through a single local journal. This release
does not change the original architecture, corpus or checkpoint. The dashboard now exposes these CLI records directly.

## Inspect the actual forward computation

From the repository root, initialize a workspace if needed and start the shell:

```sh
python3 scripts/workbench.py init
python3 scripts/workbench.py shell
```

In the shell:

```text
infer "Hello 👋" --trace
runs
run-show RUN_ID
run-step RUN_ID 0 --all
run-step RUN_ID 0 --ablate 5
run-replay RUN_ID
```

The run is saved even when --trace is omitted. The run ID is the SHA-256 of
its complete record. A run captures:

- The unmodified prompt and output, actual tokenizer output and token IDs,
  unknown-token status, which initial token was used, revision ID, config,
  random seed, token budget, stop reason, elapsed generation time, runtime versions.
- Each actual inference step, input/output token and ID, sampled probability,
  chosen unmasked score, RNG state/draw and categorical sampling interval.
- The association to the operation-journal sequence and original tensor dimensions.

Atlas Tiny uses the last recognized input token, or start. Earlier tokens do
not constitute a context window; ASCII tokenization does not emit arbitrary
emoji. Each generated token becomes the next observed input. This limitation
is explicitly visible in the run. The forward computation is the original
factorized word predictor, not a scripted response or a transformer.

run-step reconstructs the exact selected embedding row, output projection
column, per-component activation/weight/logit contribution and next-token
scores/probabilities from that run's verified immutable weights. --all shows
all vocabulary entries, including masked start/unknown entries. It checks that
the reconstructed selected probability and score agree with the recorded ones.
--ablate UNIT computes a counterfactual one-component ablation of this step,
without modifying weights or pretending that it happened during the actual run.

The recorder stores the actual sampled step values and immutable checkpoint
reference rather than duplicating the full model and all probabilities for every
token. Reconstructed values are identified as such. Replay uses the original
revision, prompt, seed and budget; the result reports text, token/draw matches
and numerical probability error. Numerical-library changes can cause differences.
Matched comparison probes and explicit probe-run executions also create
individually inspectable run records.

## Develop without accidentally replacing the selected model

```text
correct Hello --desired "there." --desired "world." --weight 10 --source "Developer experiment"
preflight
train --name greeting-preview --preview
train --name greeting-experiment
review CANDIDATE_ID
infer Hello --revision CANDIDATE_ID --trace
accept CANDIDATE_ID --ack-risk
```

Preflight validates tokenizer/vocabulary coherence, shape/rank limits, training
examples, estimates dense matrix and snapshot storage, warns of no evaluation
examples, duplicate train/eval examples and major corpus/tokenizer changes,
and rejects insufficient storage. The storage estimate is approximate, not
measured peak memory. A second training validation occurs in the numerical core.

A retained candidate is now **pending**. Inference by default still uses the
current accepted checkpoint. The candidate is immutable and inspectable; review
compares its actual distributions, vocab/config/data differences and the same
held-out dataset against its parent. The acceptance rules:

- Candidate must be pending, not rejected or already accepted. Its parent must
  still be selected, with exactly the intended staged inputs (or a clean draft
  for low-level scale/consolidation operations).
- A protected probe failure blocks acceptance, even with --ack-risk.
- Major changes (worst shared-state total variation > 0.25, changed tokenizer
  semantics, removed/reordered IDs, degraded covered evaluation NLL or coverage,
  loss of more than half of train examples, explicit component scaling) require
  --ack-risk. These are conservative experimental thresholds, not a scientific
  guarantee of safety. Inspect the actual results before acknowledging.
- Accepted means selectable in this research workspace, never production
  authorized. The original birth checkpoint and prior revisions stay intact.
  Checkout and export cannot bypass pending status. Rejection preserves evidence.

For an old pending candidate with changed inputs, use draft-history/draft-restore
to recover exact original draft against the same accepted parent, or retrain.
The same two-stage workflow applies to scale --commit and consolidate --commit.
Consolidation still enforces its own user-defined maximum distribution-change
threshold before producing any candidate.

## Protected deterministic regression probes

```text
probe-add Hello --expected ", let part of a browser experiment." --label "Historical behavior test"
probe-list
probe-run
probe-run --revision CANDIDATE_ID
review CANDIDATE_ID
```

A probe stores prompt, seed, token budget, label, and one or more explicit
acceptable continuations (--expected may be repeated). Its output is evaluated
against the candidate at actual acceptance time. When you intend to change a
behavior, explicitly revise the active probe suite (probe-remove ID, probe-add);
the previous suite and removal survive in recovery history and the journal.
Probe-run captures actual inference runs. Review and acceptance additionally
record actual evaluated outputs as part of their report. There are no permanent
hardcoded greeting tests in a fresh workspace.

These are exact deterministic smoke/regression tests, not semantic evaluations,
and cover only the specified prompts and seeds. Keep held-out examples and
separate evaluation data as well.

## Monitor operations and recover draft work

```text
status
audit --limit 20
audit --command train --limit 10
draft-history
draft-show RECOVERY_ID
draft-restore RECOVERY_ID
verify
```

Every parsed CLI workspace operation (including failed operations and read-only
inspection) gets a timestamped begin/outcome entry with arguments, before/after
revision and draft/review/probe digests, result and error where applicable.
Large inspection/history-query results are identified by digests plus arguments
instead of recursively copying them into the journal. The shell uses the same
dispatcher. Parser errors before dispatch, init failures before workspace creation,
and direct Python calls bypassing the CLI are not captured.

The SQLite journal persists across sessions. Snapshots of drafts and probe suites
are deduplicated by content hash. A reset or checkout no longer loses a staged
draft irretrievably: restore it after checking out its matching accepted base.
By default restoring a draft does not restore the probe suite; explicitly use
--restore-probes if intended. The complete before/after state is recorded.

Exclusive operation locking prevents concurrent CLI writers; a process crash
releases the OS lock. Begin events without outcomes are reported by verify.
While unresolved, mutations and exports are blocked. Investigate the journal
and selected snapshot, then use:

```text
recover --ack-interruption
```

Recovery verifies all model revisions, records the unresolved operations as
interrupted, and does not resume them or silently roll back. It is not a
filesystem repair utility; if integrity checks fail, recover from a verified
backup. Journal/state are separate durable stores, so an interrupted operation
may have completed its state write but not its outcome event. The journal
makes that ambiguity visible. No automatic production change is possible here.

Hash validation of each revision, journal event chain, run and recovery record,
plus journal-to-state checks, provide local integrity detection. They do not
establish authenticity against an attacker with full local write access;
signed authorization remains a separate development objective.

A v0.1.4 workspace can be opened in place: existing revisions retain their
previous accepted status. The first v0.1.5 command establishes a journal;
operations before that moment cannot be reconstructed from it. Back up a closed
workspace (state.json, revisions, journal.sqlite3) before upgrading or transferring.
The local journal contains full prompts, responses, corpus edits and commands.
Use private synthetic or authorized data and protect backups. There is no
network telemetry or automatic pruning. Journal verification grows with history;
this is a small-model research tool, not a high-throughput tracing platform.

## Verification

```sh
python3 tests/python-observatory-test.py
python3 tests/python-workbench-test.py
```

Tests exercise actual forward traces, probabilities and contribution sums, replay
after changing revisions, failed pending checkout/export/acceptance, protected
probe gating, stale draft protection, accepted correction, recoverable drafts,
exclusive Linux lock, simulated interruption/reconciliation, and deliberate
journal/state corruption rejection in temporary workspaces. See
research/python-observatory-validation.json. Native Android and Windows device
testing is outstanding.
