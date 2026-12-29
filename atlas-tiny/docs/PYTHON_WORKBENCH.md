# Atlas Tiny Python development workbench (v0.1.5)

A persistent, offline research environment for Atlas Tiny's **whole model state**:
training examples and their provenance, tokenizer algorithm and normalization,
vocabulary IDs, model and inference configuration, Float32 tensors, revision ancestry,
and recorded evaluation. The birth fixture is unchanged; the integrated dashboard uses this same CLI backend.

## Start

From the repository root:

```sh
python3 -m pip install -r requirements.txt
python3 scripts/workbench.py init
python3 scripts/workbench.py shell
```

Python 3 with NumPy is required. The repository pins NumPy 2.3.5 for historical
reproducibility. Use an environment with that version available; the program
does not download anything at runtime and needs no Node for Python inference/training.
Node is only required for the original JS interoperability test. Android/Debian
container operation has not been tested on a physical phone.

By default the workspace lives under `generated/cli-workbench`. For an independent
experiment use `python3 scripts/workbench.py --workspace /path/to/new-workspace init`.
The same global option must precede the command on subsequent invocations.
The workspace, not the original repository files, is updated as you work.
Keep a backup of the entire workspace to preserve all branches and experiment history.
CLI operations take an exclusive workspace lock. This version is not a concurrent
database or distributed training orchestrator.

In the interactive shell, type `help` or a command followed by `--help`.
Commands use shell-like quoting. Type `exit` to leave; changes and revisions survive
the restart. Outside the shell, prefix any command with `python3 scripts/workbench.py`.
Output is JSON, suitable for automation, pipelines and inspection.

## Guided experiment

These commands are examples to type in the shell. The initialization never inserts
a personalized greeting or correction by default.

```text
status
infer Hello --trace
tokenize "Hello 👋"
vocab --filter hello
correct Hello --desired "there." --desired "world." --weight 10 --source "Developer comparison example"
data-audit
train --name greeting-preview --preview
train --name greeting-experiment
review CANDIDATE_ID
infer Hello --revision CANDIDATE_ID --trace
accept CANDIDATE_ID --ack-risk
infer Hello --trace
history
verify
```

`correct` stages multiple equally weighted teacher-forced desired continuations;
use additional calls with different weights for unequal preference. It uses the
last recognized prompt token (the actual model state), not the entire prompt as
a special memorized reply. The example modifies the real learned factors and
the original remains accessible. The full weighted dataset is refactorized using
NumPy SVD on every train. This is not gradient-based fine-tuning or independent
localized weight patching.

## The whole-state development architecture

- **Selected snapshot:** the only state used for actual inference, tensor inspection
  and component tests. Opening it verifies every hashed file, exact revision identity,
  tensor dimensions/dtype, finite values and tokenizer metadata.
- **Draft:** editable configuration and data. Changing a tokenizer, corpus or rank
  does not mutate the selected model. `tokenize --draft`, `vocab --draft` and
  `data-audit` inspect proposed inputs; `train --preview` creates no retained revision.
- **Candidate revision:** a new immutable-by-workbench directory containing
  config, tokenizer/vocab, weighted examples, embedding and projection bytes,
  training record and content hashes. `train` retains it as pending; `review`
  evaluates its impact; `accept` explicitly selects it. Significant changes require
  --ack-risk and protected tests must pass. This is never deployment authorization.
- **History:** each revision records its parent. Checkout restores both the selected
  snapshot and its draft; it refuses to discard uncommitted draft changes unless
  explicitly told to. Revising from an earlier snapshot creates another branch.
- **Evaluation:** token-level train and eval metrics, OOV coverage, shared-state
  probability distributions, top-1 agreement, changed tokenizer IDs and config,
  added/removed/modified example IDs, raw matrix delta when dimensions align,
  matched prompt/seed probes, component ablations and rank-refactoring experiments.

## Corpus management

```text
data-list --split train --limit 5
data-add "The model runs." --source "Developer-written synthetic sentence"
data-import /path/to/corpus.txt --source "Documented authorized training source"
data-add "The model learns." --split eval --source "Reserved evaluation example"
data-audit
data-list --split eval
data-edit EXAMPLE_ID --weight 2
data-edit EXAMPLE_ID --split eval
data-remove EXAMPLE_ID
evaluate --split eval
```

Every record has a stable ID, kind, text, optional prompt, weight, train/eval split,
and source. Imports retain the input file hash alongside source notes. Text is
split into sentences at whitespace after punctuation. Review provenance and
permissions yourself; a source string does not establish authorization.
Only train examples contribute to the learned vocabulary and transition counts.
Eval metrics use the currently staged evaluation dataset against the selected
(or specified) snapshot; this lets two revisions be tested against identical
examples even if they were trained from different corpus versions.

Evaluation reports known-target NLL, perplexity, top-1, and coverage. Unknown
targets are excluded from loss and separately counted; unknown input states
are also counted. Zero evaluable targets returns null metrics. Exact duplicate
tokenized examples across splits are flagged, but this is not a comprehensive
near-duplicate or semantic leakage detector; reserve a final test set independent
of iterative tuning. NLL/perplexity are token-level and not directly comparable
across different tokenizers or differing OOV coverage. Text sequence evaluation
is teacher-forced, not a conversational quality score.

## Tokenizer and vocabulary experiments

```text
config
tokenize "Café Γειά 👋"
config --tokenizer unicode-word --normalization casefold --vocab-policy rebuild
data-add "Café déjà vu, Γειά!" --source "Synthetic Unicode test"
tokenize "CAFÉ Γειά!" --draft
vocab --draft --filter café
data-audit
train --name unicode-experiment
review CANDIDATE_ID
accept CANDIDATE_ID --ack-risk
```

Tokenizer modes: ASCII word/digit groups plus . , ! ?, Unicode word/punctuation,
and individual Unicode code points (character mode, including spaces). Normalization:
lower, Unicode NFC + casefold, none. No BPE or learned subword merge algorithm yet.
Vocabulary policy: extend retains existing IDs and appends sorted new tokens;
locked rejects any new training token; rebuild derives an entirely new vocabulary
from train examples. Tokenizer or normalization changes require rebuild. The
reserved start/end/unknown IDs remain fixed. Rank is checked against the new
vocabulary size. Training vocabulary is capped at 1,024 for the dense SVD prototype;
cost scales quadratically in storage and cubically in factorization computation.

Inference exposes tokenization, fallback prompt state, sampled token trace,
next-token probabilities, generation seed, token cap and observed elapsed time.
Changing temperature changes distribution evaluation as well as generation.

## Weights and consolidation

```text
inspect Hello there
weights embedding 43
weights projection 0
scan --limit 10
scale 5 0
scale 5 0 --commit --name component-ablation
review CANDIDATE_ID
accept CANDIDATE_ID --ack-risk
consolidate --min-rank 24 --tolerance 0.01
consolidate --min-rank 24 --tolerance 0.01 --commit
```

The scan reports activation magnitude and coverage, training-observed active states,
projection norm, mean/max/weighted ablation distribution change and each unit's
worst affected input. A low measured effect is not a semantic dormancy diagnosis.
Components are SVD basis dimensions; their coordinates and signs can change
under refactorization, so raw deltas are basis-dependent. Semantic component
alignment, causal debugging of nonlinear models, and adaptive consolidation
beyond this small architecture remain research tasks.

Standalone scaling previews are not retained unless requested. Retained candidates are pending until accepted. Consolidation
refactors the entire score matrix to each lower rank and retains the smallest
passing candidate only with explicit --commit (pending review; use accept to select); it rejects a candidate when even
one shared input exceeds the tolerance. It does not simply remove a low-norm
unit. The user's tolerance is an experimental numerical criterion, not a proof
of arbitrary-task behavior preservation. Weight edits and consolidation refuse
to silently consume dirty drafts when committing.

## Revisions and export

```text
history
compare BIRTH_ID CANDIDATE_ID --prompt Hello --prompt Atlas --seed 42 --seed 123
checkout BIRTH_ID
reset-draft
verify
export generated/export-greeting
```

IDs are SHA-256 digests of the canonical per-file manifest. Unambiguous prefixes
work as references (or `current`). Directories cannot be overwritten. Each
revision is self-contained; state selection and draft JSON are updated by atomic
replacement. No automatic online/self-modifying model behavior. The hash is an
integrity check, not a signature or authorization. An adversary with write
access to the entire workspace could construct a new valid unsigned snapshot.
Future production release systems need independent signed approval and runtime
verification. The workspace is not an OS-level sandbox.

Exports contain SafeTensors, two raw shards, tokenizer, configuration, data,
training record, experimental manifest and file hashes. For the original ASCII
lowercase tokenizer and temperature 0.65, the manifest is named
`atlas-tiny.json` and the legacy Node runner can consume it:

```sh
node scripts/run.mjs "Hello" --manifest generated/export-greeting/atlas-tiny.json
```

Alternative tokenization/normalization/temperature revisions emit only
`experimental-manifest.json` and declare legacy compatibility false; the
legacy JS runner does not support these semantics. Use Python inference from
the originating workspace for such checkpoints. All exports are experimental.
Open the integrated dashboard with the same catalog or workspace path to inspect your snapshots. Preserve the workspace to reopen arbitrary
Python revisions.

## Observability, review and recovery (v0.1.5)

See [OBSERVATORY.md](OBSERVATORY.md) for the persistent run recorder, per-step
network inspector, operation journal, recoverable drafts, protected regression
probes and preflight/review gates. This changes the v0.1.4 train/scale/consolidate
workflow: a retained candidate does not automatically become selected.

## Tests

```sh
python3 tests/python-workbench-test.py
python3 tests/python-observatory-test.py
python3 scripts/verify_original.py
node scripts/test-engine.mjs
node tests/atlas-tiny.test.mjs
python3 tests/python-dashboard-test.py
node tests/dashboard-ui.test.cjs
```

The Python test covers original generation, reconstruction of all original
distributions, actual corrective learning, held-out vocabulary isolation,
locked IDs, alternative tokenizers, explicit previews, persistent branches,
consolidation gating, direct tensor inspection, SafeTensors/shard export with
the legacy Node inference engine, integrity verification/tamper rejection,
and interactive shell. See research/python-workbench-validation.json.
