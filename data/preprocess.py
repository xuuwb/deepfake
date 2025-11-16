from typing import Dict, Any, Tuple, List
import re
import regex
import html
from PIL import Image
import io
import os
import argparse

HTML_TAG = re.compile(r"<[^>]+>")
EXTRA_SPACE = re.compile(r"\s+")
AD_NOISE = re.compile(r"(点击|关注|扫码|推广|广告)", re.I)

def clean_text(text: str, max_len: int = 2048) -> str:
    if not text:
        return ""
    s = html.unescape(text)
    s = HTML_TAG.sub(" ", s)
    s = AD_NOISE.sub(" ", s)
    s = EXTRA_SPACE.sub(" ", s).strip()
    return s[:max_len]

def simple_sentence_split(text: str) -> List[str]:
    parts = regex.split(r"(?<=[。！？!?\.])\s*", text)
    return [p.strip() for p in parts if p.strip()]

def preprocess_image(pil_img: Image.Image, size: int = 224) -> Image.Image:
    if pil_img.mode != "RGB":
        pil_img = pil_img.convert("RGB")
    return pil_img.resize((size, size))

def bytes_to_pil(img_bytes: bytes) -> Image.Image:
    return Image.open(io.BytesIO(img_bytes))

def extract_ner_and_time(text: str) -> Dict[str, Any]:
    persons = re.findall(r"[A-Z][a-z]+|[赵钱孙李张王刘陈黄周吴郑]", text)[:10]
    locations = re.findall(r"(北京|上海|广州|Shenzhen|New York|Tokyo)", text)
    times = re.findall(r"(20\d{2}[-/年]\d{1,2}[-/月]\d{1,2}日?)", text)
    return {"persons": persons, "locations": locations, "times": times}


def _is_text_file(name: str) -> bool:
    return os.path.splitext(name)[1].lower() in {".txt", ".csv", ".log"}


def _iter_text_paths(path: str) -> List[str]:
    files: List[str] = []
    if os.path.isdir(path):
        for root, _, fnames in os.walk(path):
            for fn in fnames:
                if _is_text_file(fn):
                    files.append(os.path.join(root, fn))
    else:
        if _is_text_file(path):
            files.append(path)
    return files


def _is_image_file(name: str) -> bool:
    ext = os.path.splitext(name)[1].lower()
    return ext in {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def _iter_image_paths(path: str) -> List[str]:
    files: List[str] = []
    if os.path.isdir(path):
        for root, _, fnames in os.walk(path):
            for fn in fnames:
                if _is_image_file(fn):
                    files.append(os.path.join(root, fn))
    else:
        if _is_image_file(path):
            files.append(path)
    return files


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess real datasets: clean/split text or resize images.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_clean = sub.add_parser("text-clean", help="Clean text: strip HTML/ads/extra spaces; truncate length.")
    p_clean.add_argument("--data", type=str, required=True, help="Text file or directory of text files.")
    p_clean.add_argument("--out", type=str, required=True, help="Output directory for cleaned text.")
    p_clean.add_argument("--max_len", type=int, default=2048)

    p_split = sub.add_parser("text-split", help="Split sentences per line after cleaning.")
    p_split.add_argument("--data", type=str, required=True)
    p_split.add_argument("--out", type=str, required=True)
    p_split.add_argument("--max_len", type=int, default=2048)

    p_img = sub.add_parser("image", help="Resize images to a fixed size.")
    p_img.add_argument("--data", type=str, required=True, help="Image file or directory.")
    p_img.add_argument("--out", type=str, required=True, help="Output directory for processed images.")
    p_img.add_argument("--size", type=int, default=224)

    args = parser.parse_args()

    if args.cmd in {"text-clean", "text-split"}:
        in_paths = _iter_text_paths(args.data)
        if not in_paths:
            raise SystemExit("No text files found.")
        for in_path in in_paths:
            rel = os.path.relpath(in_path, args.data) if os.path.isdir(args.data) else os.path.basename(in_path)
            base, _ = os.path.splitext(rel)
            out_path = os.path.join(args.out, f"{base}.txt")
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            try:
                with open(in_path, "r", encoding="utf-8", errors="ignore") as f:
                    lines = [line.rstrip("\n") for line in f]
                with open(out_path, "w", encoding="utf-8") as w:
                    if args.cmd == "text-clean":
                        for line in lines:
                            s = clean_text(line, max_len=args.max_len)
                            if s:
                                w.write(s + "\n")
                    else:
                        for line in lines:
                            s = clean_text(line, max_len=args.max_len)
                            if not s:
                                continue
                            for sent in simple_sentence_split(s):
                                w.write(sent + "\n")
            except Exception:
                continue
    elif args.cmd == "image":
        in_paths = _iter_image_paths(args.data)
        if not in_paths:
            raise SystemExit("No images found.")
        os.makedirs(args.out, exist_ok=True)
        for in_path in in_paths:
            rel = os.path.relpath(in_path, args.data) if os.path.isdir(args.data) else os.path.basename(in_path)
            base, _ = os.path.splitext(rel)
            out_path = os.path.join(args.out, f"{base}.jpg")
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            try:
                with Image.open(in_path) as im:
                    out_im = preprocess_image(im, size=int(args.size))
                    out_im.save(out_path, format="JPEG", quality=92)
            except Exception:
                continue
