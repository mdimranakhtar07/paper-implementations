# paper-implementations

Partial reimplementations of ML papers — my way of actually understanding them. Each folder is a self-contained reproduction of the idea, not a SOTA reimplementation.

## Papers
- `resnet/` — "Deep Residual Learning for Image Recognition" (He et al., 2016). A minimal ResNet-18 on CIFAR-10.
- `word2vec/` — "Distributed Representations of Words and Phrases" (Mikolov et al., 2013). Skip-gram with negative sampling.
- `vae/` — "Auto-Encoding Variational Bayes" (Kingma & Welling, 2014). VAE on MNIST.

Each folder has:
- `README.md` — paper summary and what I reproduced
- `model.py` — architecture
- `train.py` — training loop
- `NOTES.md` — what surprised me

## Philosophy
I try to match the paper's equations exactly, not copy an existing implementation. That's how I catch my own misunderstandings.
