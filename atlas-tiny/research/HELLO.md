# the project creator's greeting

On November 26, 2026, the project creator entered Hello and Hello 👋 on a mobile device in Eliza. Both produced:

> , let part of a browser experiment.

The repeatable continuation was not a handwritten fallback. Both prompts tokenize to hello; token ID 43 is the initial input, and seed 42 selects the same next tokens. The preserved JavaScript inference engine reproduces the screenshot's output in both modes.

The exact sequence is hello → comma → let → part → of → a → browser → experiment → period → end. The transition let → part did not occur in the original corpus. Smoothing, rank-32 approximation, and seeded sampling permit it. See hello-trace.json for the probabilities computed directly from the two archived Float32 matrices at temperature 0.65.

Eight visible output tokens and one terminating step = nine computations requiring both weights. Cold full-load: 35,328 accepted bytes. Cold streamed (20 KiB cache): 317,952 accepted bytes (310.5 KiB), because each tensor repeatedly evicts the other. These are weight payload counts rather than total memory or wire-byte measurements.

The greeting is preserved as a historical generation, not training data, and must not be hardcoded into future inference.
