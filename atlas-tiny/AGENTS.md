# Working on Atlas Tiny

Atlas Tiny is a continuous independent research/creative project with the project creator and Calliope.

- Read README.md, MODEL_CARD.md, ROADMAP.md, and provenance/ORIGIN.md before modifying the project.
- The original private repository and its birth tags are historical artifacts; this public-candidate snapshot does not include that history. Preserve the exact original weights, corpus, manifest, tokenizer and original training/inference scripts at their tracked paths. No in-place retraining.
- Give any changed corpus, vocabulary, weights, numerical method or architecture a distinct revision and directory; record the training inputs, parameters, checksums, and evaluation evidence. Use the standalone trainer as a starting point, not an excuse to overwrite the fixture.
- Distinguish measured behavior from proposed capabilities. Retained tensor cache is not total live process memory. Compare equivalent prompts, seeds, budgets, numerical tolerances and cache conditions.
- Preserve raw model outputs, including quirky ones, as evidence. Do not silently hardcode conversational replies or change the original generation algorithm to improve them.
- Keep this platform-independent. No service-specific credentials, API keys, or hosting manifests. Ask the project creator before public publication, license changes, or irreversible history rewriting.
- Run `python3 scripts/verify_original.py`, `node scripts/test-engine.mjs` and `node tests/atlas-tiny.test.mjs` before committing changes.

- After inspection changes, run `python3 scripts/build-inspection.py`. Keep CSVs derived from canonical model files. The integrated Explorer reads the selected verified snapshot.

- Keep the training workbench a separate development surface. It cannot authorize production releases. Preserve weighted-example lineage and raw generated responses. Do not add personal names or hardcoded greetings to defaults.
- After dashboard edits, run `python3 tests/python-dashboard-test.py` and `node tests/dashboard-ui.test.cjs`. Distinguish simulated DOM tests from actual device QA. Never publish an unsigned candidate.

- The Python CLI workbench tracks the whole model snapshot: configuration, tokenizer/vocabulary, corpus with provenance and eval split, weights, lineage and evaluation. Stage changes separately; don't reinterpret existing tensor IDs after tokenizer changes. Keep workspace revisions experimental and do not mislabel token-level metrics across different tokenizers.
- Run `python3 tests/python-workbench-test.py` after Python workbench changes. Preserve original model and inference engine bytes. Don't use a legacy JS runner for incompatible tokenizer/temperature revisions.

- v0.1.5: Every retained Python candidate is pending. Never bypass review/explicit acceptance and protected regression probes via checkout/export or an automatic selection. Keep the offline journal and run records linked to exact revision IDs; distinguish observed step data from reconstructed/counterfactual data. Preserve recovery evidence and log review decisions. Run `python3 tests/python-observatory-test.py` alongside the original Python and JS tests.

- v0.1.6: Treat each named model version as a distinct isolated workspace. Never modify or rebind a sealed model version; create a unique successor or fork. Preserve source checkpoint and provenance, copy protected probes by value, and keep the existing candidate review gate in every new development workspace. Fresh models must actually train on an explicit independent corpus. Seals are experimental local records, never production authorization. Run `python3 tests/python-catalog-test.py`.

- v0.1.7: The dashboard is a local, loopback-only front end to the Python CLI, not an independent trainer. Do not bypass the CLI dispatcher, candidate gate or sealed-version controls. Do not reintroduce retired browser tools; the exact historical sources remain in Git. User-generated catalogs/workspaces stay under generated/ by default and must not be committed automatically.
