"""Stub training loop for skip-gram. Real training needs a corpus + tokenizer."""
import torch
from model import SkipGram


def main():
    vocab_size = 10000
    model = SkipGram(vocab_size, emb_dim=100)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    # fake batch for shape check
    B, K = 64, 5
    centers = torch.randint(0, vocab_size, (B,))
    contexts = torch.randint(0, vocab_size, (B,))
    negs = torch.randint(0, vocab_size, (B, K))

    for step in range(50):
        opt.zero_grad()
        loss = model(centers, contexts, negs)
        loss.backward()
        opt.step()
        if step % 10 == 0:
            print(f"step {step}  loss {loss.item():.4f}")


if __name__ == "__main__":
    main()
