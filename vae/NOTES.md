# Notes while implementing

- KL divergence with a standard normal prior has a closed form — no Monte Carlo needed. Writing it out from scratch was useful: `-0.5 * sum(1 + logvar - mu^2 - exp(logvar))`.
- **Output activation matters**. For MNIST (pixels in [0,1]), sigmoid output + BCE reconstruction is the standard. Using MSE + no activation still works but samples look mushier.
- **Latent dim = 20** is a sweet spot for MNIST. At 2 you can visualize the manifold in 2D (cool demo), but reconstructions are blurry. At 200+ it becomes a regular autoencoder.
- **Posterior collapse**: when the KL term dominates, `q(z|x) -> N(0,I)` for all x and the decoder stops using z. Doesn't happen on MNIST but bites on text VAEs (a real pain).
