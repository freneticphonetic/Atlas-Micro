# Atlas Micro experimental architecture
Preserves the imported Atlas Tiny baseline. New work lives in micro/.
Target: vocabulary 4096, width 128, 7 causal blocks, 4 heads, FFN 512, context 256, tied embeddings, FP32. Learned positional embeddings and bias-free linear layers. Native inference and retrieval are separate from training. No claim of conversational competence until held-out evaluation.
