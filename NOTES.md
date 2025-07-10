# Meta-lessons from reimplementing papers

1. **Shapes first, math second.** Get the tensor shapes right end-to-end before worrying about the actual values.
2. **Overfit a batch of 2.** If the model can't memorize 2 samples to near-zero loss, something is broken. This test saved me hours on ResNet.
3. **Don't look at existing code until you've tried your own.** Looking too early replaces understanding with typing.
4. **Read the errata / follow-up papers.** Many famous papers got small details wrong; later papers quietly fix them (e.g., ResNet's zero-init γ, VAE's β-VAE for KL weighting).
5. **A "bug" is often a misreading of the paper.** When results don't match, reread the paper before blaming the framework.
