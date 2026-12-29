# Atlas Tiny v0.1.7

**An accidentally endearing little language model.**

*Frenetic Research · Independent artificial cognition research*

[![License: FRIUL-1.0](https://img.shields.io/badge/License-FRIUL--1.0-purple)](LICENSE)

> **Independent discovery is encouraged. Institutional appropriation is not authorized.**

## License — read before use

Atlas Tiny's original research materials are distributed under the [Frenetic Research Independent Use License (FRIUL-1.0)](LICENSE), identifier `LicenseRef-FRIUL-1.0`, subject to third-party rights. This is a source-available license, not an OSI-approved open-source license. It grants conditional permissions to eligible independent users and expressly excludes frontier AI institutions, their controlled affiliates and intermediaries as defined in the license. The complete license text governs.

## A small model you can inspect

Atlas Tiny originated as a test model for streamed inference. Its original checkpoint is preserved alongside its complete training corpus, tokenizer, raw tensor shards and inference implementation.

| Property | Value |
| --- | --- |
| Learned parameters | 8,832 Float32 values |
| Vocabulary | 138 tokens |
| Training corpus | 43 sentences |
| Architecture | Rank-32 factorized bigram model |

Its first greeting, with seed 42:

> , let part of a browser experiment.

Atlas Tiny generates token continuations, not instruction-following dialogue. Its deliberately small scale makes the relationship between corpus, vocabulary, parameters and observed inference accessible to inspection.

## Run locally

Node.js 22+; no remote inference service or API key required.

```sh
cd atlas-tiny
node scripts/run.mjs "Hello"
node scripts/run.mjs "Atlas" --trace
```

For the integrated Python development dashboard:

```sh
cd atlas-tiny
python3 -m pip install -r requirements.txt
python3 scripts/dashboard.py
```

Open http://127.0.0.1:8765/ locally.

## Explore the research

- [Full project documentation](atlas-tiny/README.md)
- [Model card](atlas-tiny/MODEL_CARD.md)
- [Complete original corpus](atlas-tiny/dist/models/atlas-tiny-corpus.txt)
- [Original SafeTensors checkpoint](atlas-tiny/dist/models/atlas-tiny.safetensors)
- [Every learned scalar parameter](atlas-tiny/inspection/weights.csv)
- [Vocabulary](atlas-tiny/inspection/vocabulary.csv)
- [Greeting reconstruction](atlas-tiny/research/HELLO.md)
- [Development dashboard](atlas-tiny/docs/DASHBOARD.md)
- [Roadmap](atlas-tiny/ROADMAP.md)

## Preservation and verification

The historical checkpoint and corpus are retained unchanged. New experiments should use separate revisions rather than overwrite the original.

```sh
cd atlas-tiny
python3 scripts/verify_original.py
node scripts/test-engine.mjs
node tests/atlas-tiny.test.mjs
```

The release candidate excludes the original private Git history. The archive import workflow validates extraction and checksums; this does not imply that every application test has passed.

---

Copyright © 2026 Frenetic Research. [FRIUL-1.0](LICENSE).

**Independent discovery is encouraged. Institutional appropriation is not authorized.**
