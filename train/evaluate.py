import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score

def evaluate_logits(logits: torch.Tensor, labels: torch.Tensor):
    with torch.no_grad():
        num_classes = logits.size(-1)
        probs = torch.softmax(logits, dim=-1)
        y_true = labels.cpu().numpy()
        y_pred = probs.argmax(dim=-1).cpu().numpy()

        acc = accuracy_score(y_true, y_pred)

        if num_classes == 2:
            pos_prob = probs[:, 1].cpu().numpy()
            p, r, f1, _ = precision_recall_fscore_support(y_true, (pos_prob >= 0.5), average="binary", zero_division=0)
            try:
                auc = roc_auc_score(y_true, pos_prob)
            except Exception:
                auc = 0.5
        else:
            p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
            try:
                y_onehot = F.one_hot(labels, num_classes=num_classes).cpu().numpy()
                auc = roc_auc_score(y_onehot, probs.cpu().numpy(), multi_class="ovr")
            except Exception:
                auc = 0.5

    return {"acc": acc, "precision": p, "recall": r, "f1": f1, "auc": auc}
