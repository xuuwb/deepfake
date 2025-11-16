from typing import Optional, List, Dict, Any, Tuple
from PIL import Image, ImageEnhance, ImageFilter
import random
import os
import argparse


class ImageAPIEnhancer:
    def __init__(self, provider: str = "openai", api_key: Optional[str] = None, seed: Optional[int] = None):
        self.provider = provider
        self.api_key = api_key
        self.rng = random.Random(seed)
        # TODO: 真实环境下在此初始化 SDK 客户端

    def _ensure_image(self, img: Image.Image) -> Image.Image:
        if not isinstance(img, Image.Image):
            raise TypeError("img must be a PIL.Image.Image")
        if img.mode != "RGB":
            img = img.convert("RGB")
        return img

    def _hash_to_int(self, text: str) -> int:
        return abs(hash(text)) & 0xFFFFFFFF

    def _select_palette(self, prompt: str) -> List[Tuple[int, int, int]]:
        palettes: List[List[Tuple[int, int, int]]] = [
            # sunset
            [(20, 22, 34), (77, 45, 105), (204, 93, 73), (241, 171, 99), (248, 222, 126)],
            # ocean
            [(9, 32, 63), (20, 78, 120), (30, 128, 162), (70, 170, 190), (200, 230, 240)],
            # forest
            [(23, 45, 34), (38, 84, 63), (67, 125, 93), (126, 168, 103), (198, 212, 157)],
            # neon
            [(10, 10, 10), (54, 5, 115), (0, 230, 118), (3, 218, 197), (255, 64, 129)],
            # desert
            [(49, 32, 16), (115, 84, 43), (176, 134, 74), (214, 175, 104), (240, 214, 167)],
        ]
        idx = self._hash_to_int(prompt) % len(palettes)
        return palettes[idx]

    def _lerp(self, a: float, b: float, t: float) -> float:
        return a + (b - a) * t

    def _lerp_color(self, c1: Tuple[int, int, int], c2: Tuple[int, int, int], t: float) -> Tuple[int, int, int]:
        return (
            int(self._lerp(c1[0], c2[0], t)),
            int(self._lerp(c1[1], c2[1], t)),
            int(self._lerp(c1[2], c2[2], t)),
        )

    def _smoothstep(self, t: float) -> float:
        if t <= 0.0:
            return 0.0
        if t >= 1.0:
            return 1.0
        return t * t * (3.0 - 2.0 * t)

    def _value_at(self, grid: List[List[float]], x: float, y: float) -> float:
        gx = int(x)
        gy = int(y)
        tx = x - gx
        ty = y - gy
        g00 = grid[gy][gx]
        g10 = grid[gy][gx + 1]
        g01 = grid[gy + 1][gx]
        g11 = grid[gy + 1][gx + 1]
        sx = self._smoothstep(tx)
        sy = self._smoothstep(ty)
        nx0 = self._lerp(g00, g10, sx)
        nx1 = self._lerp(g01, g11, sx)
        nxy = self._lerp(nx0, nx1, sy)
        return nxy

    def _make_grid(self, gw: int, gh: int) -> List[List[float]]:
        # grid needs +1 in each dimension for interpolation borders
        grid = []
        for j in range(gh + 1):
            row = []
            for i in range(gw + 1):
                row.append(self.rng.random())
            grid.append(row)
        return grid

    def _fractal_value_noise(self, width: int, height: int, base_cells: int = 8, octaves: int = 4, gain: float = 0.5) -> Image.Image:
        # Generate multi-octave value noise in [0,1]
        accum = [[0.0 for _ in range(width)] for _ in range(height)]
        amplitude = 1.0
        total_amp = 0.0
        cells = base_cells
        for _ in range(octaves):
            gw = max(1, cells)
            gh = max(1, int(cells * height / max(1, width)))
            grid = self._make_grid(gw, gh)
            sx = (gw) / float(width)
            sy = (gh) / float(height)
            for y in range(height):
                gy = y * sy
                for x in range(width):
                    gx = x * sx
                    val = self._value_at(grid, gx, gy)
                    accum[y][x] += val * amplitude
            total_amp += amplitude
            amplitude *= gain
            cells *= 2
        # normalize and convert to image
        img = Image.new("L", (width, height))
        px = img.load()
        inv_total = 1.0 / total_amp if total_amp > 0 else 1.0
        for y in range(height):
            for x in range(width):
                v = accum[y][x] * inv_total
                v = max(0.0, min(1.0, v))
                px[x, y] = int(v * 255)
        return img

    def _map_palette(self, gray: Image.Image, palette: List[Tuple[int, int, int]]) -> Image.Image:
        w, h = gray.size
        gpx = gray.load()
        out = Image.new("RGB", (w, h))
        opx = out.load()
        n = len(palette)
        for y in range(h):
            for x in range(w):
                t = gpx[x, y] / 255.0
                # map t across palette segments
                if n == 1:
                    c = palette[0]
                else:
                    seg = min(n - 2, int(t * (n - 1)))
                    local_t = t * (n - 1) - seg
                    c = self._lerp_color(palette[seg], palette[seg + 1], local_t)
                opx[x, y] = c
        return out

    def text_to_image(self, prompt: str, size: int = 512) -> Image.Image:
        size = int(size)
        size = 64 if size < 64 else size
        palette = self._select_palette((prompt or "").lower())
        # 将 prompt 纳入随机源影响
        local_seed = self._hash_to_int(f"{prompt}|{size}")
        old_state = self.rng.getstate()
        self.rng.seed(local_seed)
        try:
            gray = self._fractal_value_noise(size, size, base_cells=8, octaves=4, gain=0.55)
            img = self._map_palette(gray, palette)
        finally:
            self.rng.setstate(old_state)
        return img

    def text_to_image_batch(self, prompts: List[str], size: int = 512) -> List[Image.Image]:
        return [self.text_to_image(p, size) for p in prompts]

    def style_transfer(self, img: Image.Image, style: str = "cartoon") -> Image.Image:
        img = self._ensure_image(img)
        style = (style or "").lower()

        if style == "cartoon":
            img = ImageEnhance.Color(img).enhance(1.4)
            img = ImageEnhance.Contrast(img).enhance(1.3)
            img = img.filter(ImageFilter.EDGE_ENHANCE)
        elif style == "cinematic":
            img = ImageEnhance.Color(img).enhance(1.1)
            img = ImageEnhance.Contrast(img).enhance(1.2)
            img = img.filter(ImageFilter.GaussianBlur(radius=0.5))
        elif style == "sketch":
            img = img.convert("L").filter(ImageFilter.EDGE_ENHANCE_MORE).convert("RGB")
        elif style == "warm":
            img = ImageEnhance.Color(img).enhance(1.2)
        elif style == "cool":
            img = ImageEnhance.Color(img).enhance(0.9)
            img = img.filter(ImageFilter.SMOOTH)
        elif style == "sharp":
            img = ImageEnhance.Sharpness(img).enhance(1.8)
        elif style == "soft":
            img = img.filter(ImageFilter.SMOOTH_MORE)
        else:
            img = ImageEnhance.Color(img).enhance(1.0 + self.rng.random() * 0.2)
            img = ImageEnhance.Contrast(img).enhance(1.0 + self.rng.random() * 0.2)
        return img

    def style_transfer_batch(self, imgs: List[Image.Image], style: str = "cartoon") -> List[Image.Image]:
        return [self.style_transfer(im, style) for im in imgs]

    def augment(self, img: Image.Image, config: Optional[Dict[str, Any]] = None) -> Image.Image:
        img = self._ensure_image(img)
        cfg = {
            "resize": 224,
            "hflip_p": 0.5,
            "vflip_p": 0.0,
            "rotate_deg": 10,
            "random_crop_ratio": [0.9, 1.0],
            "brightness": [0.95, 1.05],
            "contrast": [0.95, 1.05],
            "saturation": [0.95, 1.05],
            "blur_p": 0.15,
            "blur_radius": [0.5, 1.0],
            "noise_p": 0.1,
            "noise_sigma": [2.0, 5.0],
        }
        if config:
            cfg.update(config)

        # 随机翻转
        if self.rng.random() < float(cfg["hflip_p"]):
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
        if self.rng.random() < float(cfg["vflip_p"]):
            img = img.transpose(Image.FLIP_TOP_BOTTOM)

        # 随机旋转（填充边）
        max_deg = abs(float(cfg["rotate_deg"]))
        if max_deg > 0:
            angle = self.rng.uniform(-max_deg, max_deg)
            img = img.rotate(angle, resample=Image.BILINEAR, expand=True, fillcolor=(128, 128, 128))

        # 随机裁剪后中心缩放
        rmin, rmax = cfg["random_crop_ratio"]
        r = self.rng.uniform(float(rmin), float(rmax))
        w, h = img.size
        new_w, new_h = int(w * r), int(h * r)
        left = (w - new_w) // 2
        top = (h - new_h) // 2
        img = img.crop((left, top, left + new_w, top + new_h))

        # 颜色抖动
        def _sample(a, b):
            return self.rng.uniform(float(a), float(b))
        bmin, bmax = cfg["brightness"]
        cmin, cmax = cfg["contrast"]
        smin, smax = cfg["saturation"]
        img = ImageEnhance.Brightness(img).enhance(_sample(bmin, bmax))
        img = ImageEnhance.Contrast(img).enhance(_sample(cmin, cmax))
        img = ImageEnhance.Color(img).enhance(_sample(smin, smax))

        # 模糊
        if self.rng.random() < float(cfg["blur_p"]):
            rmin, rmax = cfg["blur_radius"]
            radius = _sample(rmin, rmax)
            img = img.filter(ImageFilter.GaussianBlur(radius=radius))

        # 噪声
        if self.rng.random() < float(cfg["noise_p"]):
            nmin, nmax = cfg["noise_sigma"]
            sigma = _sample(nmin, nmax)
            noise = Image.effect_noise(img.size, sigma).convert("RGB")
            img = Image.blend(img, noise, alpha=0.08)

        # 调整到目标尺寸
        final = int(cfg["resize"]) if cfg["resize"] else None
        if final and final > 0:
            img = img.resize((final, final), resample=Image.BILINEAR)

        return img

    def augment_batch(self, imgs: List[Image.Image], config: Optional[Dict[str, Any]] = None) -> List[Image.Image]:
        return [self.augment(im, config) for im in imgs]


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
    parser = argparse.ArgumentParser(description="Apply image augmentation or style transfer to a real dataset.")
    parser.add_argument("--data", type=str, required=True, help="Path to an image file or a directory of images.")
    parser.add_argument("--out", type=str, required=True, help="Output directory to save processed images.")
    parser.add_argument("--mode", type=str, default="augment", choices=["augment", "style"], help="Processing mode.")
    parser.add_argument("--style", type=str, default="cartoon", help="Style when mode=style.")
    parser.add_argument("--seed", type=int, default=42)
    # Augment config overrides
    parser.add_argument("--resize", type=int, default=224)
    parser.add_argument("--hflip_p", type=float, default=0.5)
    parser.add_argument("--vflip_p", type=float, default=0.0)
    parser.add_argument("--rotate_deg", type=float, default=10.0)
    parser.add_argument("--random_crop_min", type=float, default=0.9)
    parser.add_argument("--random_crop_max", type=float, default=1.0)
    parser.add_argument("--brightness_min", type=float, default=0.95)
    parser.add_argument("--brightness_max", type=float, default=1.05)
    parser.add_argument("--contrast_min", type=float, default=0.95)
    parser.add_argument("--contrast_max", type=float, default=1.05)
    parser.add_argument("--saturation_min", type=float, default=0.95)
    parser.add_argument("--saturation_max", type=float, default=1.05)
    parser.add_argument("--blur_p", type=float, default=0.15)
    parser.add_argument("--blur_radius_min", type=float, default=0.5)
    parser.add_argument("--blur_radius_max", type=float, default=1.0)
    parser.add_argument("--noise_p", type=float, default=0.1)
    parser.add_argument("--noise_sigma_min", type=float, default=2.0)
    parser.add_argument("--noise_sigma_max", type=float, default=5.0)
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    enhancer = ImageAPIEnhancer(seed=args.seed)

    cfg = {
        "resize": args.resize,
        "hflip_p": args.hflip_p,
        "vflip_p": args.vflip_p,
        "rotate_deg": args.rotate_deg,
        "random_crop_ratio": [args.random_crop_min, args.random_crop_max],
        "brightness": [args.brightness_min, args.brightness_max],
        "contrast": [args.contrast_min, args.contrast_max],
        "saturation": [args.saturation_min, args.saturation_max],
        "blur_p": args.blur_p,
        "blur_radius": [args.blur_radius_min, args.blur_radius_max],
        "noise_p": args.noise_p,
        "noise_sigma": [args.noise_sigma_min, args.noise_sigma_max],
    }

    in_paths = _iter_image_paths(args.data)
    if not in_paths:
        raise SystemExit("No images found. Provide an image file or directory containing images.")

    for in_path in in_paths:
        rel = os.path.relpath(in_path, args.data) if os.path.isdir(args.data) else os.path.basename(in_path)
        base, ext = os.path.splitext(rel)
        out_path = os.path.join(args.out, f"{base}.jpg")
        os.makedirs(os.path.dirname(out_path), exist_ok=True)

        try:
            with Image.open(in_path) as im:
                if args.mode == "augment":
                    out_im = enhancer.augment(im, cfg)
                else:
                    out_im = enhancer.style_transfer(im, style=args.style)
                out_im.save(out_path, format="JPEG", quality=92)
        except Exception:
            # Skip files that PIL cannot decode
            continue
