# Atlas Tiny

**An accidentally endearing little language model.**

Created by the project creator and Calliope on November 26, 2026, as a test model for the Eliza / Atlas streamed-inference experiment. Atlas Tiny has 8,832 learned Float32 parameters, a 138-token vocabulary, and an original corpus of 43 sentences (266 word occurrences).

His first greeting to the project creator, with seed 42:

> , let part of a browser experiment.

The independent repository preserves his original model forever, while giving future revisions a place to grow.

## Open the development dashboard (v0.1.7)

The integrated graphical front end and Python CLI now share a single workbench,
catalog, checkpoint store, inference engine and review policy. The original
Explorer survives as the **Explorer** section, alongside inference, tokenizer
and data inspection, training, model versions, review and audit.

```sh
python3 -m pip install -r requirements.txt
python3 scripts/dashboard.py
```

Open **http://127.0.0.1:8765/** in a local browser. Initialize the catalog
on first launch, select the historical sealed Atlas Tiny, then create a successor
or independent fork to experiment. No cloud service, remote API or JavaScript
training engine is required. See [docs/DASHBOARD.md](docs/DASHBOARD.md).

The earlier standalone browser workbench and explorer are no longer maintained
or shipped as current files. Their exact sources remain in the original Git
commits/tags.

## Quick start (Node.js 22+)

No dependencies, downloads, keys, or inference server are needed to run the original model.

```sh
node scripts/run.mjs "Hello"
node scripts/run.mjs "Hello 👋" --mode stream
node scripts/run.mjs "Hello" --seed 123
node scripts/run.mjs "Atlas" --trace
```

The prompt is a seed for continuation, not a conversational instruction. Default sampling seed is 42; the model generates until its end token or the token limit.

## Tests / preservation checks

```sh
python3 scripts/verify_original.py
node scripts/test-engine.mjs
node tests/atlas-tiny.test.mjs
python3 tests/python-workbench-test.py
python3 tests/python-observatory-test.py
python3 tests/python-catalog-test.py
python3 tests/python-dashboard-test.py
node tests/dashboard-ui.test.cjs
```

The birth revision is tagged `fixture-v1` and `atlas-tiny-birth`. Do not overwrite its weights, vocabulary, corpus, or original code. The checkpoint and raw shards are included; you do not need to recreate them to use the model.

## Explore

- [MODEL_CARD.md](MODEL_CARD.md) — architecture, data, capabilities, limitations and exact provenance.
- [dist/models/atlas-tiny-corpus.txt](dist/models/atlas-tiny-corpus.txt) — complete training corpus.
- [dist/models/atlas-tiny.json](dist/models/atlas-tiny.json) — vocabulary and tensor manifest.
- [dist/models/atlas-tiny.safetensors](dist/models/atlas-tiny.safetensors) — original checkpoint.
- [dist/models/atlas-tiny-0.bin](dist/models/atlas-tiny-0.bin), [atlas-tiny-1.bin](dist/models/atlas-tiny-1.bin) — exact raw weights, separated for streaming.
- [dist/atlas.js](dist/atlas.js) — unchanged original resolver, tokenizer and inference implementation.
- [src/tokenizer.mjs](src/tokenizer.mjs) — easy-to-import tokenizer interface and seed encoding.
- [scripts/build-fixture.py](scripts/build-fixture.py) — unchanged original training script.
- [research/HELLO.md](research/HELLO.md) — reconstruction of the project creator's greeting from the learned weights.
- [research/hello-trace.json](research/hello-trace.json) — exact observed transition probabilities.
- [ROADMAP.md](ROADMAP.md) — future scaling and evaluation, without changing the original model.
- [AGENTS.md](AGENTS.md) — collaboration and preservation expectations for future coding sessions.

## Inspection exports and rebuilding

- [inspection/weights.csv](inspection/weights.csv): every one of the 8,832 scalar parameters, with tensor name and row/column coordinates.
- [inspection/vocabulary.csv](inspection/vocabulary.csv): all 138 token IDs and strings.
- [docs/DASHBOARD.md](docs/DASHBOARD.md): integrated graphical interface, commands and model inspection.
- [CHANGELOG.md](CHANGELOG.md): repository consolidation history.

Regenerate the CSVs without retraining, network access, or NumPy:

```sh
python3 scripts/build-inspection.py
```

## Train a new revision (optional)

Install NumPy in a Python environment, ideally pinned to the historical version for baseline comparisons:
```sh
python -m pip install -r requirements.txt
python scripts/train.py --corpus dist/models/atlas-tiny-corpus.txt --rank 32 --revision tiny-v2-experiment --output generated/tiny-v2-experiment
node scripts/run.mjs "Hello" --manifest generated/tiny-v2-experiment/atlas-tiny.json
```

The new trainer uses the same count/smoothing/log-probability/SVD approach, makes a new vocabulary from the supplied corpus, and refuses to overwrite an existing output directory. It does not alter the original fixture. Custom generated outputs are not committed automatically; validate and explicitly add them as a new version when appropriate.

The original historical training script is retained for reproducibility. To run it without risking the birth checkpoint, use an isolated temporary directory and invoke the original script by absolute path; it writes its outputs relative to the current working directory.

## Repository continuity

This repository is independent of Eliza's hosting platform. This sanitized source snapshot can be developed locally or imported into a new repository. The original Git history is retained privately. No public remote has been created. The selected distribution license is the Frenetic Research Independent Use License (FRIUL-1.0; LicenseRef-FRIUL-1.0), reproduced in [LICENSE](LICENSE). It applies to original project materials, subject to third-party rights. Treat it as a private collaborative project until the project creator makes a publication decision.

## Python development workbench (v0.1.4)

The full-state Python CLI is the single development backend:
persistent experimental revisions, configurable tokenizers and vocabularies,
provenance-tracked train/eval data, weighted response correction, real training,
token traces, component and tensor inspection, consolidation gating, comparison,
rollback and interoperable exports.

```sh
python3 -m pip install -r requirements.txt
python3 scripts/workbench.py init
python3 scripts/workbench.py shell
```

See [docs/PYTHON_WORKBENCH.md](docs/PYTHON_WORKBENCH.md) for the commands,
architecture, verification and limitations. No production checkpoint is changed.

## Development observatory (v0.1.5)

The Python CLI now persistently records inference runs and operation history,
reconstructs observed generation steps against exact checkpoints, protects
deterministic regression probes, supports draft recovery, and requires explicit
review/acceptance before selecting any newly retained candidate. Use
`runs`, `run-show`, `run-step`, `run-replay`, `preflight`, `review`,
`accept`, `audit`, and `draft-history`. See [docs/OBSERVATORY.md](docs/OBSERVATORY.md).

Training no longer automatically changes the selected revision.

## Atlas family model catalog (v0.1.6)

Named model identities and independently isolated versions are now first-class
development objects. Initialize the catalog to register the sealed historical
Atlas Tiny, create a successor or separate fork from an accepted checkpoint,
or train a fresh model from its own corpus.

```sh
python3 scripts/workbench.py catalog-init
python3 scripts/workbench.py model-list
python3 scripts/workbench.py --model atlas-tiny@fixture-v1 model-version 0.1.0
python3 scripts/workbench.py --model atlas-tiny@0.1.0 shell
```

See [docs/MODEL_CATALOG.md](docs/MODEL_CATALOG.md) for the full workflow,
model sealing, inherited tests, lineage, exports and limitations. Existing
anonymous workspaces remain usable through both CLI and dashboard.
