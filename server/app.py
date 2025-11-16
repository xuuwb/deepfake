import io
import torch
from fastapi import FastAPI, UploadFile, Form
from fastapi.responses import JSONResponse
from typing import List

from PIL import Image
from torchvision import transforms

from models.align_engine import FourWayAligner
from models.fusion_classifier import FusionClassifier
from models.external_verifier import ExternalVerifier
from train.train_real_fusion import EncoderAbstraction, build_temporal_spatial_hints
from train.config import CONFIG


app = FastAPI(title="Fake News Detection API", version="1.0")

device = CONFIG["device"] if torch.cuda.is_available() else "cpu"
encoder = EncoderAbstraction(device=device)
aligner = FourWayAligner(dim=encoder.dim).to(device).eval()
clf = FusionClassifier(base_dim=encoder.dim, extra_dim=6, hidden=512, num_classes=2).to(device).eval()
verifier = ExternalVerifier(threshold=CONFIG["align_threshold"])

norm = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
])

def infer_one(title: str, content: str, image: Image.Image):
    # 向量编码
    txt_vec = encoder.text_encode([title + " " + content])
    img_t = norm(image).unsqueeze(0).to(device)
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
            buf = io.BytesIO()
            image.save(buf, format="PNG")
            img_bytes = buf.getvalue()
            ext = verifier.verify([img_bytes], [title], [content])["results"][0]
            support = torch.tensor([[ext.get("support_score", 0.5)]], device=device, dtype=txt_vec.dtype)
            urls, status = ext.get("urls", []), ext.get("status", "unknown")
        except Exception as e:
            status, urls = f"error: {e}", []

    # 融合分类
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

@app.post("/predict")
async def predict(
    title: str = Form(...),
    content: str = Form(...),
    image: UploadFile = None
):
    try:
        if image is None:
            return JSONResponse({"error": "Image is required"}, status_code=400)

        img = Image.open(io.BytesIO(await image.read())).convert("RGB")
        result = infer_one(title, content, img)
        return JSONResponse(result)
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@app.post("/batch_predict")
async def batch_predict(
    titles: List[str] = Form(...),
    contents: List[str] = Form(...),
    images: List[UploadFile] = None
):
    try:
        if images is None or len(images) != len(titles):
            return JSONResponse({"error": "titles/contents/images 数量必须一致"}, status_code=400)

        results = []
        for i in range(len(titles)):
            img = Image.open(io.BytesIO(await images[i].read())).convert("RGB")
            result = infer_one(titles[i], contents[i], img)
            results.append({
                "title": titles[i],
                "content": contents[i],
                "prediction": result
            })
        return JSONResponse(results)
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)
