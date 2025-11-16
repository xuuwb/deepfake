from typing import List, Dict, Any
import json
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torch
from .preprocess import clean_text, preprocess_image, bytes_to_pil

class MultiModalDataset(Dataset):
    def __init__(self, records: List[Dict[str, Any]], label_mapping_path: str, img_size: int = 224):
        with open(label_mapping_path, "r", encoding="utf-8") as f:
            self.label_map = json.load(f)
        self.records = records
        self.img_size = img_size

    def __len__(self): 
        return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        title = clean_text(r.get("title", ""))
        content = clean_text(r.get("content", ""))
        label_name = r.get("label", "Unknown")
        label = self.label_map.get(label_name, -1)
        img_bytes = r.get("image_bytes", None)
        img_path = r.get("image_path", None)

        if img_bytes is not None:
            img = preprocess_image(bytes_to_pil(img_bytes), size=self.img_size)
        elif img_path is not None:
            try:
                pil_img = Image.open(img_path).convert("RGB")
            except Exception:
                pil_img = Image.new("RGB", (self.img_size, self.img_size), (255, 255, 255))
            img = preprocess_image(pil_img, size=self.img_size)
        else:
            img = Image.new("RGB", (self.img_size, self.img_size), (255, 255, 255))

        return {
            "title": title,
            "content": content,
            "image": img,
            "label": torch.tensor(label, dtype=torch.long),
            "image_bytes": img_bytes,
            "image_path": img_path,
        }

def build_dataloader(records, label_mapping_path, batch_size=8, num_workers=0, shuffle=True, pin_memory=False, img_size=224, persistent_workers=False, worker_seed: int | None = None, norm_mean=None, norm_std=None, use_weighted_sampler=False):
    ds = MultiModalDataset(records, label_mapping_path, img_size=img_size)
    def collate_fn(batch):
        from torchvision import transforms
        to_tensor = transforms.ToTensor()
        images = torch.stack([to_tensor(x["image"]) for x in batch], dim=0)
        if norm_mean is not None and norm_std is not None:
            norm = transforms.Normalize(mean=norm_mean, std=norm_std)
            images = norm(images)
        titles = [x["title"] for x in batch]
        contents = [x["content"] for x in batch]
        labels = torch.stack([x["label"] for x in batch])
        image_bytes = [x["image_bytes"] for x in batch]
        return {"images": images, "titles": titles, "contents": contents, "labels": labels, "image_bytes": image_bytes}
    def _seed_worker(worker_id):
        if worker_seed is None:
            return
        import random, numpy as np
        seed = worker_seed + worker_id
        random.seed(seed)
        np.random.seed(seed % (2**32 - 1))
        torch.manual_seed(seed)
    sampler = None
    if use_weighted_sampler:
        # 根据类别计数构造权重
        import collections
        counts = collections.Counter([r.get("label", "Unknown") for r in records])
        class_to_weight = {c: 1.0 / max(n, 1) for c, n in counts.items()}
        sample_weights = [class_to_weight.get(r.get("label", "Unknown"), 1.0) for r in records]
        from torch.utils.data import WeightedRandomSampler
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
        shuffle = False

    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_fn,
        persistent_workers=persistent_workers if num_workers > 0 else False,
        worker_init_fn=_seed_worker if worker_seed is not None else None,
    )
