"""Skip-gram model with negative sampling."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SkipGram(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int = 100):
        super().__init__()
        self.in_emb = nn.Embedding(vocab_size, emb_dim, sparse=False)
        self.out_emb = nn.Embedding(vocab_size, emb_dim, sparse=False)
        nn.init.uniform_(self.in_emb.weight, -0.5 / emb_dim, 0.5 / emb_dim)
        nn.init.zeros_(self.out_emb.weight)

    def forward(self, centers, contexts, negs):
        v_c = self.in_emb(centers)          # (B, d)
        v_o = self.out_emb(contexts)        # (B, d)
        v_n = self.out_emb(negs)            # (B, k, d)

        pos_score = (v_c * v_o).sum(dim=1)  # (B,)
        pos_loss = F.logsigmoid(pos_score)

        neg_score = torch.bmm(v_n, v_c.unsqueeze(2)).squeeze(2)  # (B, k)
        neg_loss = F.logsigmoid(-neg_score).sum(dim=1)

        return -(pos_loss + neg_loss).mean()
