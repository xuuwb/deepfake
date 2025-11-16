import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from typing import List, Tuple
import random
import os
import argparse

class CharVocab:
    def __init__(self, texts: List[str], min_freq: int = 1):
        from collections import Counter
        cnt = Counter("".join(texts))
        chars = ["<PAD>", "<BOS>", "<EOS>", "<UNK>"] + [c for c,n in cnt.items() if n >= min_freq]
        self.itos = chars
        self.stoi = {c:i for i,c in enumerate(self.itos)}

    def encode(self, s: str, max_len: int) -> List[int]:
        ids = [self.stoi.get(c, self.stoi["<UNK>"]) for c in s[:max_len-2]]
        return [self.stoi["<BOS>"]] + ids + [self.stoi["<EOS>"]] + [self.stoi["<PAD>"]]*(max_len-len(ids)-2)

    def decode(self, ids: List[int]) -> str:
        toks = []
        for i in ids:
            if i <= 0: continue
            t = self.itos[i]
            if t in ["<BOS>", "<EOS>", "<PAD>"]: continue
            toks.append(t)
        return "".join(toks)

class TextDataset(Dataset):
    def __init__(self, texts: List[str], vocab: CharVocab, max_len=256):
        self.vocab = vocab
        self.max_len = max_len
        self.data = [vocab.encode(t, max_len) for t in texts]

    def __len__(self): return len(self.data)
    def __getitem__(self, idx): 
        x = torch.tensor(self.data[idx], dtype=torch.long)
        return x, x  # 自编码器重建

class Generator(nn.Module):
    def __init__(self, vocab_size, emb=256, hid=512):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb)
        self.lstm = nn.LSTM(emb, hid, batch_first=True)
        self.fc = nn.Linear(hid, vocab_size)

    def forward(self, x):
        e = self.emb(x)
        h, _ = self.lstm(e)
        return self.fc(h)

class Discriminator(nn.Module):
    def __init__(self, vocab_size, emb=128, hid=256):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb)
        self.lstm = nn.LSTM(emb, hid, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hid*2, 1)

    def forward(self, x):
        e = self.emb(x)
        h, _ = self.lstm(e)
        # 使用最后一步隐藏状态平均池化
        logit = self.fc(h.mean(dim=1))
        return logit.squeeze(-1)

def sample_from_logits(logits, top_k=8):
    # 简单 top-k 采样
    probs = torch.softmax(logits, dim=-1)
    topk = torch.topk(probs, k=min(top_k, probs.size(-1)), dim=-1)
    # 采样最后一步 token
    idx = torch.multinomial(topk.values[:, -1, :], 1)
    last_tok = topk.indices[:, -1, :].gather(1, idx)
    return last_tok.squeeze(1)

@torch.no_grad()
def generate_text(gen: Generator, vocab: CharVocab, max_len=200, device="cpu"):
    bos = torch.tensor([[vocab.stoi["<BOS>"]]], device=device)
    x = bos.repeat(1, max_len)
    logits = gen(x)
    pred = logits.argmax(-1).squeeze(0).tolist()
    return vocab.decode(pred)

def train_gan(texts: List[str], epochs=3, batch_size=16, max_len=256, lr=1e-3, device="cpu"):
    vocab = CharVocab(texts)
    ds = TextDataset(texts, vocab, max_len=max_len)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=True)

    gen = Generator(len(vocab.itos)).to(device)
    dis = Discriminator(len(vocab.itos)).to(device)
    ce = nn.CrossEntropyLoss(ignore_index=0)
    opt_g = torch.optim.Adam(gen.parameters(), lr=lr)
    opt_d = torch.optim.Adam(dis.parameters(), lr=lr)

    for ep in range(epochs):
        for x, y in dl:
            x, y = x.to(device), y.to(device)

            # 1) 训练判别器
            dis.train(); gen.eval()
            with torch.no_grad():
                g_logits = gen(x)
                g_pred = g_logits.argmax(-1)
            real_logit = dis(x)
            fake_logit = dis(g_pred)
            d_loss = (nn.functional.softplus(-real_logit).mean() + nn.functional.softplus(fake_logit).mean())
            opt_d.zero_grad(); d_loss.backward(); opt_d.step()

            # 2) 训练生成器（重建 + 迷惑判别器）
            gen.train(); dis.eval()
            g_logits = gen(x)
            rec_loss = ce(g_logits.view(-1, g_logits.size(-1)), y.view(-1))
            fake_logit = dis(g_logits.argmax(-1))
            fool_loss = nn.functional.softplus(-fake_logit).mean()
            g_loss = rec_loss + 0.1 * fool_loss
            opt_g.zero_grad(); g_loss.backward(); opt_g.step()

        print(f"[GAN] epoch {ep+1}/{epochs} d_loss={d_loss.item():.4f} g_loss={g_loss.item():.4f}")

    return gen, vocab

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a simple char-level text GAN on a real dataset.")
    parser.add_argument("--data", type=str, required=True, help="Path to a UTF-8 text file (one sample per line) or a directory of .txt files.")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_len", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    def load_texts(path: str) -> List[str]:
        texts: List[str] = []
        if os.path.isdir(path):
            for root, _, files in os.walk(path):
                for fname in files:
                    if fname.lower().endswith(".txt"):
                        fpath = os.path.join(root, fname)
                        try:
                            with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                                for line in f:
                                    t = line.strip()
                                    if t:
                                        texts.append(t)
                        except Exception:
                            continue
        else:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    t = line.strip()
                    if t:
                        texts.append(t)
        return texts

    texts = load_texts(args.data)
    if not texts:
        raise SystemExit("No texts loaded. Please provide a valid file or directory with .txt content.")

    train_gan(texts, epochs=args.epochs, batch_size=args.batch_size, max_len=args.max_len, lr=args.lr, device=args.device)
