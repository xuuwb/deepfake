import torch
import torch.nn as nn

class MLPClassifier(nn.Module):
    def __init__(self, in_dim=768, hidden=512, num_classes=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, num_classes)
        )
    def forward(self, x): return self.net(x)
