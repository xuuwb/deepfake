import os, io, json
from typing import List
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from PIL import Image

from data.dataloader import build_dataloader
import csv
from models.align_engine import FourWayAligner
from models.fusion_classifier import FusionClassifier
from models.losses import BinaryCELoss
from models.distillation import DistillLoss
from models.external_verifier import ExternalVerifier
from train.config import CONFIG
from utils.data_io import load_records, split_records

class EncoderAbstraction(nn.Module):
    def __init__(self, device: str):
        super().__init__()
        self.device = device
        self.backend = None
        self.dim = 768
        self._init_backend()

    def _init_backend(self):
        try:
            from transformers import AutoTokenizer, AutoProcessor, AutoModelForVision2Seq
            model_name = os.environ.get("QWEN_VL_NAME", "Qwen/Qwen2.5-VL-1.4B-Instruct")
            self.qwen_tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
            self.qwen_processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
            self.qwen_model = AutoModelForVision2Seq.from_pretrained(
                model_name, torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32, trust_remote_code=True
            ).to(self.device).eval()
            self.backend = "qwen"
            self.dim = getattr(self.qwen_model.config, "hidden_size", self.dim)
            print(f"[Encoder] Using Qwen2.5-VL: {model_name}, dim={self.dim}")
            return
        except Exception as e:
            print(f"[Encoder] Qwen init failed: {e} -> fallback to CLIP")

        from transformers import CLIPModel, CLIPProcessor
        self.clip_name = os.environ.get("CLIP_NAME", "openai/clip-vit-base-patch32")
        self.clip_processor = CLIPProcessor.from_pretrained(self.clip_name)
        self.clip_model = CLIPModel.from_pretrained(self.clip_name).to(self.device).eval()
        self.backend = "clip"
        self.dim = self.clip_model.config.projection_dim
        print(f"[Encoder] Using CLIP: {self.clip_name}, dim={self.dim}")

    @torch.no_grad()
    def text_encode(self, texts: List[str]) -> torch.Tensor:
        if self.backend == "qwen":
            toks = self.qwen_tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=CONFIG.get("max_len", 256)).to(self.device)
            out = self.qwen_model.language_model(**toks, output_hidden_states=True)
            return out.hidden_states[-1].mean(dim=1)
        inputs = self.clip_processor(text=texts, return_tensors="pt", padding=True).to(self.device)
        vec = self.clip_model.get_text_features(**inputs)
        return vec / (vec.norm(dim=-1, keepdim=True) + 1e-6)

    @torch.no_grad()
    def image_encode(self, images: torch.Tensor) -> torch.Tensor:
        if self.backend == "qwen":
            imgs = []
            for t in images:
                t = (t * 255.0).clamp(0,255).byte().permute(1,2,0).cpu().numpy()
                imgs.append(Image.fromarray(t))
            vis_inputs = self.qwen_processor(images=imgs, return_tensors="pt").to(self.device)
            out = self.qwen_model.vision_model(**vis_inputs)
            vec = out.pooler_output if hasattr(out, "pooler_output") and out.pooler_output is not None else out.last_hidden_state.mean(dim=1)
            return vec
        # CLIP
        from PIL import Image as PILImage
        imgs = []
        for t in images:
            t = (t * 255.0).clamp(0,255).byte().permute(1,2,0).cpu().numpy()
            imgs.append(PILImage.fromarray(t))
        inputs = self.clip_processor(images=imgs, return_tensors="pt").to(self.device)
        vec = self.clip_model.get_image_features(**inputs)
        return vec / (vec.norm(dim=-1, keepdim=True) + 1e-6)

def build_temporal_spatial_hints(batch, device):
    return torch.randn(batch, 128, device=device), torch.randn(batch, 128, device=device)

def main():
    # 设备自动选择
    device = CONFIG["device"] if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

    def fake_img_bytes():
        img = Image.new("RGB", (256,256), (200, 230, 240))
        b = io.BytesIO(); img.save(b, format="PNG")
        return b.getvalue()

    os.makedirs("data", exist_ok=True)
    with open("data/label_mapping.json", "w", encoding="utf-8") as f:
        json.dump({"Fake": 0, "Real": 1}, f, ensure_ascii=False, indent=2)

    # 加载与划分
    all_records = load_records(CONFIG.get("dataset_path", "data/train.jsonl"))
    train_records, val_records = split_records(all_records, CONFIG.get("val_ratio", 0.0), seed=CONFIG.get("seed"))

    # 训练 DataLoader
    loader = build_dataloader(
        train_records,
        CONFIG.get("label_mapping_path", "data/label_mapping.json"),
        batch_size=CONFIG.get("batch_size", 2),
        num_workers=CONFIG.get("num_workers", 0),
        pin_memory=CONFIG.get("pin_memory", False),
        img_size=CONFIG.get("img_size", 224),
        shuffle=CONFIG.get("shuffle", True),
        persistent_workers=CONFIG.get("persistent_workers", False),
        worker_seed=CONFIG.get("seed", None),
        norm_mean=CONFIG.get("norm_mean"),
        norm_std=CONFIG.get("norm_std"),
        use_weighted_sampler=CONFIG.get("use_weighted_sampler", False),
    )

    # 验证 DataLoader（如有）
    val_loader = None
    if len(val_records) > 0:
        val_loader = build_dataloader(
            val_records,
            CONFIG.get("label_mapping_path", "data/label_mapping.json"),
            batch_size=CONFIG.get("batch_size", 2),
            num_workers=CONFIG.get("num_workers", 0),
            pin_memory=CONFIG.get("pin_memory", False),
            img_size=CONFIG.get("img_size", 224),
            shuffle=False,
            persistent_workers=CONFIG.get("persistent_workers", False),
            worker_seed=CONFIG.get("seed", None),
            norm_mean=CONFIG.get("norm_mean"),
            norm_std=CONFIG.get("norm_std"),
            use_weighted_sampler=False,
        )

    # 模块
    encoder = EncoderAbstraction(device=device)
    # 可选冻结编码器
    if CONFIG.get("freeze_encoder", True):
        for p in encoder.parameters():
            p.requires_grad = False
    aligner = FourWayAligner(dim=encoder.dim, use_dual_sentiment=True, fuse_scalar=True).to(device)
    # 额外特征：4个子对齐+1个final+1个support = 6
    clf = FusionClassifier(base_dim=encoder.dim, extra_dim=6, hidden=512, num_classes=CONFIG.get("num_classes", 2), dropout=0.3).to(device)
    criterion = BinaryCELoss()
    distill_loss = None
    teacher = None
    if CONFIG.get("distill_enable", False):
        distill_loss = DistillLoss(alpha=CONFIG.get("distill_alpha", 0.5), temperature=CONFIG.get("distill_temperature", 2.0))
        # Teacher 结构与 student 一致：对齐器+分类器
        teacher = FourWayAligner(dim=encoder.dim, use_dual_sentiment=True, fuse_scalar=True).to(device)
        teacher_clf = FusionClassifier(base_dim=encoder.dim, extra_dim=6, hidden=512, num_classes=CONFIG.get("num_classes", 2), dropout=0.3).to(device)
        teacher.eval(); teacher_clf.eval()
        for p in teacher.parameters(): p.requires_grad = False
        for p in teacher_clf.parameters(): p.requires_grad = False
        ckpt_path = CONFIG.get("teacher_checkpoint", "")
        if ckpt_path and os.path.exists(ckpt_path):
            try:
                ckpt = torch.load(ckpt_path, map_location=device)
                teacher.load_state_dict(ckpt["aligner"], strict=False)
                teacher_clf.load_state_dict(ckpt["classifier"], strict=False)
                print(f"[Distill] Loaded teacher from {ckpt_path}")
            except Exception as e:
                print(f"[Distill] Failed to load teacher: {e}")
    params = list(aligner.parameters()) + list(clf.parameters())
    optimizer = torch.optim.Adam(params, lr=CONFIG["lr"])
    total_steps = max(1, len(loader) * CONFIG["epochs"]) 
    if CONFIG.get("use_onecycle", True):
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=CONFIG["lr"], total_steps=total_steps, pct_start=CONFIG.get("warmup_ratio", 0.05)
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, CONFIG["epochs"]))
    verifier = ExternalVerifier(threshold=CONFIG["align_threshold"])

    # 归一化已在 DataLoader 中

    # 设定随机种子
    if CONFIG.get("seed") is not None:
        import random, numpy as np
        seed = int(CONFIG["seed"])
        random.seed(seed); np.random.seed(seed % (2**32 - 1)); torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    use_amp = CONFIG.get("use_amp", False) and torch.cuda.is_available()
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    grad_accum = max(1, int(CONFIG.get("grad_accum_steps", 1)))

    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True

    best_acc = -1.0
    os.makedirs(CONFIG.get("output_dir", "outputs"), exist_ok=True)
    for ep in range(CONFIG["epochs"]):
        encoder.eval(); aligner.train(); clf.train()
        total, correct, loss_sum = 0, 0, 0.0

        step = 0
        for batch in loader:
            images = batch["images"].to(device, non_blocking=True)
            titles, contents = batch["titles"], batch["contents"]
            labels = batch["labels"].to(device).long()
            image_bytes = batch["image_bytes"]

            # 编码
            texts = [t + " " + c for t, c in zip(titles, contents)]
            txt_vec = encoder.text_encode(texts)     # [B,D]
            img_vec = encoder.image_encode(images)   # [B,D]

            # 对齐
            temp_hint, spat_hint = build_temporal_spatial_hints(txt_vec.size(0), device)
            align_out = aligner(txt_vec, img_vec, temp_hint, spat_hint)
            # 5个分数
            sem = align_out["semantic"]  # [B,1]
            emo = align_out["emotion"]   # [B,1]
            tmp = align_out["temporal"]  # [B,1]
            spa = align_out["spatial"]   # [B,1]
            fin = align_out["final"]     # [B,1]

            # 触发外部验证（对齐分数低于阈值）
            need = (fin.squeeze(-1) < CONFIG["align_threshold"]).tolist()
            support_scores = [0.5] * len(need)
            if CONFIG.get("external_verifier_enable", True) and (ep+1) >= CONFIG.get("external_verifier_start_epoch", 1) and any(need):
                idxs = [i for i, f in enumerate(need) if f]
                imgs_b = [image_bytes[i] for i in idxs]
                t_sel  = [titles[i] for i in idxs]
                c_sel  = [contents[i] for i in idxs]
                try:
                    ext = verifier.verify(imgs_b, t_sel, c_sel)["results"]
                    for j, i in enumerate(idxs):
                        support_scores[i] = float(ext[j].get("support_score", 0.5))
                except Exception as e:
                    print(f"[External Verify] error: {e}")

            support = torch.tensor(support_scores, dtype=txt_vec.dtype, device=device).unsqueeze(-1)  # [B,1]

            # 主表示 & 额外特征
            base_vec = (txt_vec + img_vec) / 2.0                         # [B,D]
            extra = torch.cat([sem, emo, tmp, spa, fin, support], dim=1) # [B,6]

            with torch.cuda.amp.autocast(enabled=use_amp):
                logits = clf(base_vec, extra)  # [B,2]
                loss = criterion(logits, labels)
                if distill_loss is not None and (ep + 1) >= CONFIG.get("distill_start_epoch", 1):
                    with torch.no_grad():
                        t_out = teacher(txt_vec, img_vec, temp_hint, spat_hint)
                        t_extra = torch.cat([t_out["semantic"], t_out["emotion"], t_out["temporal"], t_out["spatial"], t_out["final"], support], dim=1)
                        t_logits = teacher_clf((txt_vec + img_vec)/2.0, t_extra)
                    loss = distill_loss(logits, t_logits, labels)

            loss = loss / grad_accum
            if use_amp:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if (step + 1) % grad_accum == 0:
                if use_amp:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(params, max_norm=CONFIG.get("grad_clip_norm", 1.0))
                if use_amp:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                if hasattr(scheduler, 'step'):
                    scheduler.step()
            step += 1

            loss_sum += loss.item() * labels.size(0)
            total += labels.size(0)
            correct += (logits.argmax(dim=-1) == labels).sum().item()

        epoch_loss = loss_sum/total
        epoch_acc = correct/total
        print(f"[Epoch {ep+1}/{CONFIG['epochs']}] loss={epoch_loss:.4f} acc={epoch_acc:.4f}")
        # 验证与早停
        should_eval = (val_loader is not None) and ((ep + 1) % max(1, CONFIG.get("eval_every_epoch", 1)) == 0)
        if should_eval:
            aligner.eval(); clf.eval()
            import math
            from train.evaluate import evaluate_logits
            all_logits, all_labels = [], []
            with torch.no_grad():
                for vb in val_loader:
                    vimages = vb["images"].to(device, non_blocking=True)
                    vtexts = [t + " " + c for t, c in zip(vb["titles"], vb["contents"])]
                    vtxt = encoder.text_encode(vtexts)
                    vimg = encoder.image_encode(vimages)
                    vtemp, vspat = build_temporal_spatial_hints(vtxt.size(0), device)
                    vout = aligner(vtxt, vimg, vtemp, vspat)
                    vextra = torch.cat([vout["semantic"], vout["emotion"], vout["temporal"], vout["spatial"], vout["final"], torch.full_like(vout["final"], 0.5)], dim=1)
                    vlogits = clf((vtxt + vimg)/2.0, vextra)
                    all_logits.append(vlogits)
                    all_labels.append(vb["labels"].to(device))
            all_logits = torch.cat(all_logits, dim=0)
            all_labels = torch.cat(all_labels, dim=0)
            metrics = evaluate_logits(all_logits, all_labels)
            print(f"[Val] acc={metrics['acc']:.4f} f1={metrics['f1']:.4f} auc={metrics['auc']:.4f}")

            # 早停 & 保存最优
            key_metric = metrics.get('acc', 0.0)
            if key_metric > best_acc:
                best_acc = key_metric
                save_path = os.path.join(CONFIG.get("output_dir", "outputs"), "best.pt")
                torch.save({
                    "aligner": aligner.state_dict(),
                    "classifier": clf.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "epoch": ep,
                    "acc": key_metric,
                    "config": CONFIG,
                }, save_path)
                print(f"[Save] best checkpoint -> {save_path} (acc={key_metric:.4f})")
                no_improve = 0
            else:
                no_improve = locals().get('no_improve', 0) + 1
                patience = CONFIG.get('early_stop_patience', 3)
                if no_improve >= patience:
                    print(f"[EarlyStop] No improvement for {patience} evals. Stop.")
                    break

        # 保存 last
        last_path = os.path.join(CONFIG.get("output_dir", "outputs"), "last.pt")
        torch.save({
            "aligner": aligner.state_dict(),
            "classifier": clf.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": ep,
            "acc": epoch_acc,
            "config": CONFIG,
        }, last_path)
        # 保存最优
        if CONFIG.get("save_best", True) and epoch_acc > best_acc:
            best_acc = epoch_acc
            save_path = os.path.join(CONFIG.get("output_dir", "outputs"), "best.pt")
            torch.save({
                "aligner": aligner.state_dict(),
                "classifier": clf.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": ep,
                "acc": epoch_acc,
                "config": CONFIG,
            }, save_path)
            print(f"[Save] best checkpoint -> {save_path} (acc={epoch_acc:.4f})")

if __name__ == "__main__":
    main()
