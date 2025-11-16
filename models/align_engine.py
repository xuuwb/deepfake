import torch
import torch.nn as nn
import torch.nn.functional as F

class SentimentHead(nn.Module):
    def __init__(self, dim=768, num_classes=3):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(dim, dim//2), nn.ReLU(), nn.Linear(dim//2, num_classes)
        )
    def forward(self, x):  # [B, D]
        return self.fc(x)

class GatingAttention(nn.Module):
    def __init__(self, dim=768, heads: int = 4):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.scale = (dim // heads) ** -0.5
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.proj = nn.Linear(dim, dim)
        self.gate = nn.Linear(dim, 1)

    def forward(self, t, v):  # [B, D], [B, D]
        B, D = t.size()
        H = self.heads
        def split_heads(x):
            return x.view(B, H, D // H)
        q = split_heads(self.q(t))
        k = split_heads(self.k(v))
        val = split_heads(self.v(v))
        att = torch.softmax((q * k).sum(-1, keepdim=True) * self.scale, dim=-1)
        att = att.clamp_min(0.0).clamp_max(1.0)
        out = (att * val).view(B, D)
        g = torch.sigmoid(self.gate(t + v))
        out = g * self.proj(out) + (1 - g) * t
        return out

class FourWayAligner(nn.Module):
    def __init__(self, dim=768, use_dual_sentiment=True, fuse_scalar=True):
        super().__init__()
        self.use_dual_sentiment = use_dual_sentiment
        self.fuse_scalar = fuse_scalar
        if use_dual_sentiment:
            self.sent_head_text = SentimentHead(dim)
            self.sent_head_image = SentimentHead(dim)
        else:
            self.sent_head = SentimentHead(dim)
        self.att = GatingAttention(dim)
        # 时空对齐：把 rule 提示映射到同空间
        self.temporal_proj = nn.Linear(128, dim)
        self.spatial_proj  = nn.Linear(128, dim)
        # 融合层
        fuse_in = dim*4 + (4 if fuse_scalar else 0)
        self.fuse = nn.Sequential(
            nn.Linear(fuse_in, dim), nn.ReLU(),
            nn.Linear(dim, dim//2), nn.ReLU(),
            nn.Linear(dim//2, 1)
        )

    def forward(self, txt_vec, img_vec, temporal_hint, spatial_hint):
        # 1) 语义对齐：cosine 相似度
        sem_align = F.cosine_similarity(txt_vec, img_vec, dim=-1, eps=1e-6).unsqueeze(-1)  # [B,1]

        # 2) 情感对齐
        if self.use_dual_sentiment:
            s_t = torch.softmax(self.sent_head_text(txt_vec), dim=-1)
            s_i = torch.softmax(self.sent_head_image(img_vec), dim=-1)
        else:
            s_t = torch.softmax(self.sent_head(txt_vec), dim=-1)
            s_i = torch.softmax(self.sent_head(img_vec), dim=-1)
        emo_align = F.cosine_similarity(s_t, s_i, dim=-1).unsqueeze(-1)  # [B,1]

        # 3) 时空对齐：project 提示到同维度后与文本/图像做一致性
        t_proj = self.temporal_proj(temporal_hint)  # [B,D]
        s_proj = self.spatial_proj(spatial_hint)    # [B,D]
        # 使用均值替代乘积，稳定梯度
        temp_align = 0.5*(F.cosine_similarity(txt_vec, t_proj, dim=-1).unsqueeze(-1) +
                          F.cosine_similarity(img_vec, t_proj, dim=-1).unsqueeze(-1))
        spat_align = 0.5*(F.cosine_similarity(txt_vec, s_proj, dim=-1).unsqueeze(-1) +
                          F.cosine_similarity(img_vec, s_proj, dim=-1).unsqueeze(-1))

        # 4) 跨模态注意力对齐
        cross_vec = self.att(txt_vec, img_vec)  # [B,D]

        # 融合：拼接 [txt_vec, img_vec, cross_vec, cross_mean] 与 4 个标量
        cross_mean = (cross_vec + txt_vec + img_vec) / 3.0
        scalar_feats = torch.cat([sem_align, emo_align, temp_align, spat_align], dim=-1)  # [B,4]
        feats_expand = torch.cat([txt_vec, img_vec, cross_vec, cross_mean], dim=-1)  # [B,4D]
        if self.fuse_scalar:
            fuse_in = torch.cat([feats_expand, scalar_feats], dim=-1)
        else:
            fuse_in = feats_expand
        score = torch.sigmoid(self.fuse(fuse_in))  # [B,1]
        # 返回各子对齐分数 + 总分
        return {
            "semantic": sem_align,
            "emotion": emo_align,
            "temporal": temp_align,
            "spatial":  spat_align,
            "final":    score
        }
