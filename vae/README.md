# VAE (Variational Autoencoder)

Paper: "Auto-Encoding Variational Bayes" — Kingma & Welling (2014).

## The core idea
Learn a latent representation `z` with a prior (usually standard normal). Encode `x -> q(z|x)`, decode `z -> p(x|z)`. Train by maximizing the ELBO:

    L = E_q[log p(x|z)] - KL(q(z|x) || p(z))

The reparameterization trick (`z = μ + σ·ε, ε ~ N(0,1)`) makes this differentiable w.r.t. `μ, σ`.

## What I built
A simple MLP VAE on MNIST. 20-dimensional latent space. Samples from `N(0, I)` through the decoder produce digit-like images.
