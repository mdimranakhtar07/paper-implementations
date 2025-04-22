# Notes while implementing

- The "two embeddings per word" thing (`in_emb` for centers, `out_emb` for contexts) is easy to get wrong. Using one shared matrix sort-of works but loses ~3-5% on analogy tasks.
- **Negative sampling distribution**: paper says `P(w) ∝ freq(w)^0.75`. Taking it to the 0.75 power dampens the effect of frequent words. Without it, negatives are almost always "the", "a", "of".
- **Subsampling of frequent words** (drop "the" with probability ~0.9 during training) is not strictly needed for the loss but massively improves the learned embeddings.
