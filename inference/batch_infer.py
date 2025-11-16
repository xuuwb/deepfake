import os
import json
import torch
from PIL import Image
from torchvision import transforms
from typing import List, Dict, Any

from models.align_engine import FourWayAligner
from models.fusion_classifier import FusionClassifier
from models.external_verifier import ExternalVerifier
from train.train_real_fusion import EncoderAbstraction, build_temporal_spatial_hints
from train.config import CONFIG


def load_model(device="cpu"):
    encoder = EncoderAbstraction(device=device)
    aligner = FourWayAligner(dim=encoder.dim).to(device).eval()
    clf = FusionClassifier(base_dim=encoder.dim, extra_dim=6, hidden=512, num_classes=2).to(device).eval()
    verifier = ExternalVerifier(threshold=CONFIG["align_threshold"])
    return encoder, aligner, clf, verifier


def infer_one(encoder, aligner, clf, verifier, title: str, content: str, image_path: str, device="cpu"):
    norm = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
    ])

    # 文本与图像向量
    txt_vec = encoder.text_encode([title + " " + content])
    img = Image.open(image_path).convert("RGB")
    img_t = norm(img).unsqueeze(0).to(device)
    img_vec = encoder.image_encode(img_t)

    # 对齐
    temp_hint, spat_hint = build_temporal_spatial_hints(1, device)
    align_out = aligner(txt_vec, img_vec, temp_hint, spat_hint)
    sem, emo, tmp, spa, fin = (align_out[k] for k in ["semantic","emotion","temporal","spatial","final"])

    # 外部验证
    support = torch.tensor([[0.5]], device=device, dtype=txt_vec.dtype)
    urls, status = [], "skip"
    if fin.item() < CONFIG["align_threshold"]:
        try:
            with open(image_path, "rb") as f:
                img_bytes = f.read()
            ext = verifier.verify([img_bytes], [title], [content])["results"][0]
            support = torch.tensor([[ext.get("support_score", 0.5)]], device=device, dtype=txt_vec.dtype)
            urls, status = ext.get("urls", []), ext.get("status", "unknown")
        except Exception as e:
            status, urls = f"error: {e}", []

    # 拼接特征
    base_vec = (txt_vec + img_vec) / 2.0
    extra = torch.cat([sem, emo, tmp, spa, fin, support], dim=1)
    logits = clf(base_vec, extra)
    pred = logits.argmax(dim=-1).item()
    prob = torch.softmax(logits, dim=-1)[0, pred].item()

    label = "Fake" if pred == 0 else "Real"
    return {
        "label": label,
        "prob": prob,
        "scores": {
            "semantic": sem.item(),
            "emotion": emo.item(),
            "temporal": tmp.item(),
            "spatial": spa.item(),
            "final_align": fin.item(),
            "support": support.item(),
        },
        "external": {"status": status, "urls": urls}
    }


def main(input_json: str, output_json: str, device="cpu"):
    with open(input_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    encoder, aligner, clf, verifier = load_model(device)

    results = []
    for i, item in enumerate(data):
        title, content, image = item["title"], item["content"], item["image"]
        print(f"[{i+1}/{len(data)}] 推理中: {title[:15]}...")
        res = infer_one(encoder, aligner, clf, verifier, title, content, image, device)
        item["prediction"] = res
        results.append(item)

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, required=True, help="输入 JSON 文件路径")
    parser.add_argument("--output", type=str, required=True, help="输出 JSON 文件路径")
    args = parser.parse_args()

    device = CONFIG["device"] if torch.cuda.is_available() else "cpu"
    main(args.input, args.output, device)
