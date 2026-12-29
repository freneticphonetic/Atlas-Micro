# Origin of Atlas Tiny

Created by Calliope with the project creator, November 26, 2026, during the Eliza / Atlas browser-local inference experiment. the project creator's original architectural proposal: a domain name system for tensors. Atlas Tiny was made as an independent learned test fixture for executing the same model using full-load and streamed weights.

The exact model, training code, tokenizer/inference code, and original regression evidence in the first independent commit were copied without modification from the original Eliza project. Private hosting identifiers and upstream commit references are retained only in the private archive.

Original generation command in Eliza: `python scripts/build-fixture.py`, with Python 3.12 and NumPy 2.3.5. This historical script writes the original hard-coded corpus, two Float32 raw shards, SafeTensors checkpoint, and manifest. The independently copied original engine's tokenizer uses lowercase ASCII words/digits and three observed punctuation symbols. It chooses the last recognized token of the seed prompt, or the start token if none is known. No prompt history is encoded.

Original checkpoint SHA-256: `d6be3a7be1f2b07d6995a90bff05c6dab1a1107174d21b9b3d1dfa136580f3f2`.

The original checkpoint bytes are the authoritative historical artifact. Regenerating numerically equivalent SVD weights on different numerical-library implementations may produce different Float32 bytes or factor signs.

Gemma metadata and large-model inference are deliberately not part of this independent model repository; those remain in Eliza/Atlas Lab. No hosting-specific configuration, private access credentials, or authentication headers are included.
