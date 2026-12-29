# Atlas family model catalog — v0.1.6

An experimental revision and a named model version are different concepts.

- A **revision** is a content-addressed checkpoint of configuration, tokenizer,
  vocabulary, corpus, weights and experimental record.
- A **model identity** is a distinct named member of the family.
- A **model version** is an independently isolated workbench for that identity.
  It can start from scratch or from a verified source revision.
- A **sealed version** binds its identity permanently within the workbench to an
  accepted checkpoint and its protected probe suite. All further development
  is done in a new version or a distinct fork. Sealing is local experimental
  reproducibility, NOT signed production authorization or public publication.

The original Atlas Tiny remains the historical fixture. The new catalog
automatically registers it as `atlas-tiny@fixture-v1`. The existing anonymous
CLI workspaces (v0.1.4/v0.1.5) remain usable and are not reorganized or overwritten.

## Initialize and select models

From the repository root:

```sh
python3 -m pip install -r requirements.txt
python3 scripts/workbench.py catalog-init
python3 scripts/workbench.py model-list
python3 scripts/workbench.py --model atlas-tiny@fixture-v1 model-info
python3 scripts/workbench.py --model atlas-tiny@fixture-v1 infer Hello --trace
```

The default catalog directory is `generated/model-catalog`. For another catalog,
use `--catalog /path/to/catalog` before the command. Names and version labels
are lowercase slugs of 1–64 ASCII letters, digits, periods, underscores or
hyphens; uniqueness is enforced. Model version labels are chosen deliberately
by the developer, not inferred from repository tags.

Select a model explicitly with `--model NAME@VERSION` (mutually exclusive with
`--workspace`). To open the interactive shell in the named version:

```sh
python3 scripts/workbench.py --model atlas-tiny@fixture-v1 shell
```

Inside the shell, `model-list`, `model-info`, and `use NAME@VERSION` list,
inspect and select models. The use command changes the shell's working
workspace, not any checkpoint. Inference logs identify the model version,
revision and release ID if sealed. Workbench commands are otherwise unchanged.

## Create a successor from an existing model

The selected source version must be sealed. In the shell:

```text
use atlas-tiny@fixture-v1
model-version 0.1.0
use atlas-tiny@0.1.0
model-info
infer Hello
```

Or use the equivalent command:

```sh
python3 scripts/workbench.py --model atlas-tiny@fixture-v1 model-version 0.1.0
```

This creates a separate development directory with byte-identical copies of
the accepted source revision and its ancestor chain, its own journal and
draft, and a copy of the source's protected probes. It does not share writable
tensor files or alter the original model. The source descriptor includes
the exact source revision, source named identity digest and source seal ID.
The original selected model stays selected in its own workspace; explicitly
select the new model version to work on it.

The initial source may generate the same outputs in the new workspace because
its weights and configuration have not changed. Development of the successor
uses the existing preflight, training previews, pending candidate review and
acceptance system. Only the development version can be edited:

```text
correct Hello --desired "there." --desired "world." --weight 10 --source "Synthetic example"
preflight
train --name greeting-update
review CANDIDATE_ID
infer Hello --revision CANDIDATE_ID --trace
accept CANDIDATE_ID --ack-risk
probe-add Hello --expected "there." --expected "world." --label "Desired version behavior"
probe-run
model-seal --note "Reviewed experimental successor"
```

A failing inherited probe still blocks the candidate. If deliberately changing
the behavior of the new version, revise the new version's probe suite explicitly;
the source version's tests and checkpoint remain untouched. No implicit probe
override is introduced. Both versions remain available, and their historical
run/step inspection is tied to their own immutable revisions.

## Fork a different model identity from the selected accepted model

```text
use atlas-tiny@fixture-v1
model-fork atlas-scout 0.0.1
use atlas-scout@0.0.1
model-info
```

This is a named new identity, initialized with exactly the selected accepted
checkpoint of the source, not a new architecture or a fresh training run.
The source can be an accepted checkpoint in a named development version or
sealed version; pending/rejected snapshots cannot seed the fork. Draft edits
are deliberately not copied; the copied model is the selected accepted snapshot.
The protected suite is copied by value. The fork is a new development
workspace. It does not inherit the earlier operation journal, only the
verified source ancestry, identity/provenance, model content and protected
probes. The source's complete history stays in the source workspace.
Catalog initialization and forking preserve the birth repository files.

An anonymous existing workspace can also seed a named identity:

```sh
python3 scripts/workbench.py --workspace /path/to/existing-workspace \
  model-fork atlas-experiment 0.0.1
```

An external/anonymous source is identified by its verified snapshot and
fingerprints; a source not in this catalog cannot be independently
cross-checked against the external directory later. Its copied ancestry
is independently verified. Source workspaces remain unmodified except for
the normal append-only audit entry recording the fork command.

## Create an entirely new model from a corpus

```sh
python3 scripts/workbench.py model-create atlas-independent 0.0.1 \
  --corpus /path/to/authorized-corpus.txt --source "Documented source" \
  --rank 16 --tokenizer unicode-word --normalization casefold
python3 scripts/workbench.py --model atlas-independent@0.0.1 shell
```

This performs fresh weighted-count/SVD training using the chosen configuration
and source corpus, without copying or using Atlas Tiny's learned weights or
vocabulary. The initial trained checkpoint is selected by the explicit creation
operation; it starts as a development model, not a sealed version. Use appropriate
rank (no larger than its vocabulary), inspect and evaluate before sealing. The
fresh root has its own corpus hash, training record, actual tensor fingerprints,
and origin; verification no longer requires fresh roots to equal the historical
birth. The original repository artifacts are still verified separately.

Only the original factorized-bigram architecture is implemented. "New model"
does not mean arbitrary transformer architecture, new routing model type or
learned subword tokenizer yet. Those require separately implemented architecture
and training adapters.

## Seal, protect, and export

A seal permanently binds this named version to the currently accepted revision
and records the model fingerprint, configuration, vocabulary, corpus and
tensor hashes, protected probe suite and its measured results. It requires
a clean draft and no unresolved pending candidates. All protected probes must
pass. It is an explicit local research action:

```text
model-seal --note "Reviewed version; retain unchanged"
```

Once sealed, development commands are blocked, even when opened through the
direct --workspace path. Read-only inspection, inference with its journal,
historical runs, verification, source copying into new versions/forks and export
of the sealed version remain available. It is not possible to unseal, overwrite,
rename or reuse an existing identity/version label via the catalog CLI.

Export a particular version:

```sh
python3 scripts/workbench.py --model atlas-tiny@0.1.0 export generated/v2-export
```

The SafeTensors package includes model-version.json with its exact identity,
checkpoint and seal record; it participates in the export hash manifest. Legacy
JS-compatible snapshots continue to run with the existing engine. If a version
is still in development, export includes its identity but no seal, and the
usual accepted-only export restriction. The seal is unsigned; production use
must eventually require independent cryptographic authorization.

## Verify and preserve

```text
model-list
model-info
catalog-verify
```

The catalog index records every registered identity digest, detects missing
version directories, and refuses conflicting identities. Whole-catalog verification
validates each workspace, revision, journal, sealed fingerprint and local
cross-model ancestry. Every retained snapshot is copied, not hard-linked.
The original birth artifacts in the repository remain byte-identical.
Per-version operations are locked and journaled. Catalog creation uses a
staged directory; registering a version installs its complete directory and
then atomically replaces the index. A crash in that narrow interval can leave
an index/directory mismatch; the catalog fails closed instead of overwriting
or guessing. Preserve files and restore a verified backup. Back up the full
catalog (including index and each workspace) when no operations are running.

These measures prevent unintended changes through this workbench and detect
ordinary on-disk corruption. Someone with sufficient OS/file access can bypass
the CLI and modify files, and an adversary who controls the entire store can
rewrite hashes and journals. Do not mistake a workbench seal for cryptographic
authentication or OS-level write protection. Independent signed authorization
and authenticated runtime tensor access are future work.

## Tests

```sh
python3 tests/python-catalog-test.py
python3 tests/python-observatory-test.py
python3 tests/python-workbench-test.py
```

The catalog test creates only temporary synthetic models and versions. It
checks identical initial bytes and independent files, protected source state,
blocked sealed edits (including direct path), duplicate rejection, real
corrective successor training, probe gating, distinct model fork, genuinely
fresh training and its successor, anonymous workspace adoption, named inference
records, exported model metadata and original JS inference, missing versions,
external tensor corruption, and complete catalog verification. No test
candidate is included as a released user model. Physical Android/Windows tests
remain outstanding.
