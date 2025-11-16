import torch
import torch.nn as nn
import torch.nn.functional as F

class DistillLoss(nn.Module):
    def __init__(self, alpha=0.5, temperature=2.0):
        super().__init__()
        self.alpha = alpha
        self.temperature = temperature
        self.ce = nn.CrossEntropyLoss()

    def forward(self, student_logits, teacher_logits, targets):
        # 硬标签
        hard = self.ce(student_logits, targets)
        # 软标签（温度缩放）
        T = self.temperature
        s = F.log_softmax(student_logits / T, dim=-1)
        t = F.softmax(teacher_logits / T, dim=-1)
        soft = F.kl_div(s, t, reduction="batchmean") * (T * T)
        return self.alpha * hard + (1 - self.alpha) * soft
