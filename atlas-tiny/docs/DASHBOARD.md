# Atlas Development Dashboard

Version 0.1.7 consolidates the original model explorer and browser training workbench into the graphical front end for the Python workbench. It is not a second trainer. Every operation calls the same Python CLI entry point and uses its verified files, model-selection policies, journal and review gates.

## Launch

From the repository root (Python with NumPy, plus any local browser):

```sh
python3 -m pip install -r requirements.txt
python3 scripts/dashboard.py
```

Open http://127.0.0.1:8765/ on the same device. Keep the terminal running. Ctrl+C stops the server; wait for current operations to finish first. On Android with a local Linux environment, use that environment's Python and open the address in the Android browser if loopback networking is shared.

The default catalog is `generated/model-catalog`; the default anonymous workspace is `generated/cli-workbench`. Existing directories are reused, not migrated. Override them explicitly:

```sh
python3 scripts/dashboard.py --catalog /path/to/catalog --workspace /path/to/workspace --model atlas-tiny@fixture-v1 --port 8765
```

Initialize the catalog once through Overview or Model catalog. The historical model is sealed. Create a successor from it (or fork a new identity) to enable edits. To train an independent model, supply a local UTF-8 corpus file and provenance. Training data imports and exports use **paths on the Python host**, not browser uploads/downloads. Do not open the server on a network interface or use it as a public service.

## Integrated sections

- **Overview:** selected model/revision, rank/vocabulary/parameter counts, architecture, draft and pending states, recorded runs.
- **Model catalog:** verify, select, create successors and independent forks, train fresh models, seal accepted versions, export.
- **Inference:** prompt, historical checkpoint selector, seed, budget, recorded raw continuation, token probabilities, provenance, observed trace and reconstructed forward calculation for each step, hypothetical ablation and exact replay.
- **Explorer:** inspect the geometry, tensor rows, vocabulary, original or historical immutable corpus, actual component activity and ablation effects. Scale and rank-consolidation experiments target only the active unsealed checkpoint and never select a retained candidate automatically.
- **Data / tokenizer:** stage configuration, tokenize text with selected or draft tokenizer, stage/import/edit/remove examples and audit split/coverage. Immutable checkpoint data and mutable draft data are deliberately distinguished.
- **Training / review:** stage desired continuations; preflight; preview or retain a candidate; compare revisions, evaluate, review risk flags and protected probe results, explicitly accept or reject. Review must be refreshed after model or draft changes. Candidate acceptance is enforced by the CLI.
- **Audit / recovery:** persistent operation journal, verification, historical draft/probe snapshots and explicit recovery of interrupted operations.
- **CLI console:** use the actual workbench subcommands, with quoted arguments and `--help`. No system shell, and model/workspace options are selected separately. This exposes additional advanced flags without duplicating all CLI forms.

## Architecture and safety

Browser HTML/CSS/JS renders results. The Python standard-library loopback server accepts JSON through an exact-host and same-origin authenticated endpoint with a per-launch nonce, a command allowlist, and no shell execution. It serializes commands from this server instance. The CLI retains its own locks, provenance and review policies. Do not run concurrent external modifications against a live workspace; after an interrupted or disconnected operation, inspect the journal before retrying. Large operations are synchronous; there is a busy indicator, not simulated progress or cancellation.

Local seals and integrity hashes detect corruption and prohibit edits through the normal workbench; they are not proof against an actor with unrestricted filesystem access. The dashboard is for a trusted local developer, not multi-user authentication or production deployment. Models remain experimental.

## Heritage and continuity

The Explorer name, dark inspection-oriented design, tensor/vocabulary/corpus access and exploratory corrective-training workflow acknowledge the original tools without maintaining separate legacy applications. Historical code remains in the Git bundle: `atlas-tiny-v0.1.2` (Explorer), `atlas-tiny-v0.1.3` (browser workbench). Current birth weights, original tokenizer/inference engine, original trainer, model provenance and CSV exports are preserved byte-for-byte.

## Validation

```sh
python3 scripts/verify_original.py
python3 tests/python-dashboard-test.py
node tests/dashboard-ui.test.cjs
```

The Python integration test drives the live loopback HTTP adapter and real CLI in isolated temporary directories. The JS test exercises the dashboard's DOM contract and its live backend. Neither constitutes physical device or browser-rendering QA.
