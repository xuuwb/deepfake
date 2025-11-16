import argparse
import torch
from PIL import Image
from torchvision import transforms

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


def run_inference(title: str, content: str, image_path: str, device="cpu"):
    encoder, aligner, clf, verifier = load_model(device)
    norm = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
    ])

    # 文本与图像
    text = title + " " + content
    txt_vec = encoder.text_encode([text])  # [1,D]

    img = Image.open(image_path).convert("RGB")
    img_t = norm(img).unsqueeze(0).to(device)
    img_vec = encoder.image_encode(img_t)  # [1,D]

    # 对齐
    temp_hint, spat_hint = build_temporal_spatial_hints(1, device)
    align_out = aligner(txt_vec, img_vec, temp_hint, spat_hint)
    sem, emo, tmp, spa, fin = (align_out[k] for k in ["semantic","emotion","temporal","spatial","final"])

    # 外部验证
    support = torch.tensor([[0.5]], device=device, dtype=txt_vec.dtype)
    if fin.item() < CONFIG["align_threshold"]:
        try:
            with open(image_path, "rb") as f:
                img_bytes = f.read()
            ext = verifier.verify([img_bytes], [title], [content])["results"][0]
            support = torch.tensor([[ext.get("support_score", 0.5)]], device=device, dtype=txt_vec.dtype)
            ext_urls = ext.get("urls", [])
            ext_status = ext.get("status", "unknown")
        except Exception as e:
            ext_urls, ext_status = [], f"error: {e}"
    else:
        ext_urls, ext_status = [], "skip"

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
        "external": {
            "status": ext_status,
            "urls": ext_urls,
        }
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--title", type=str, required=True, help="新闻标题")
    parser.add_argument("--content", type=str, required=True, help="新闻正文")
    parser.add_argument("--image", type=str, required=True, help="图片路径")
    args = parser.parse_args()

    device = CONFIG["device"] if torch.cuda.is_available() else "cpu"

    result = run_inference(args.title, args.content, args.image, device)
    print("=== 预测结果 ===")
    print(f"Label: {result['label']} (prob={result['prob']:.3f})")
    print("=== 对齐分数 ===")
    for k,v in result["scores"].items():
        print(f"{k}: {v:.3f}")
    print("=== 外部验证 ===")
    print(f"Status: {result['external']['status']}")
    if result["external"]["urls"]:
        print("Evidence URLs:")
        for u in result["external"]["urls"]:
            print(" -", u)


if __name__ == "__main__":
    main()
