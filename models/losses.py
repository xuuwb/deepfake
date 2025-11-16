import torch
import torch.nn as nn
import torch.nn.functional as F

class BinaryCELoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.ce = nn.CrossEntropyLoss()
    def forward(self, logits, labels):
        return self.ce(logits, labels)

class ContrastiveLoss(nn.Module):
    def __init__(self, margin=0.2):
        super().__init__()
        self.margin = margin
    def forward(self, a, p, n):
        # 三元组式：max(0, d(a,p) - d(a,n) + margin)
        d_ap = 1 - F.cosine_similarity(a, p)  # [B]
        d_an = 1 - F.cosine_similarity(a, n)  # [B]
        loss = torch.clamp(d_ap - d_an + self.margin, min=0.0).mean()
        return loss
