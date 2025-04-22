# Word2Vec (skip-gram with negative sampling)

Paper: "Distributed Representations of Words and Phrases and their Compositionality" — Mikolov et al. (2013).

## The core idea
Learn word embeddings by predicting context words from a center word. Negative sampling makes training feasible on large vocabularies (no softmax over 100k words).

## Loss (skip-gram + NS)
For a (center, context) pair `(c, o)` and negative samples `n_1, ..., n_k`:

    -log σ(v_o · v_c) - Σ log σ(-v_n_i · v_c)

## What I built
A minimal skip-gram implementation. Trained on a 10MB text corpus. Evaluated with analogy tests ("king - man + woman = queen").
