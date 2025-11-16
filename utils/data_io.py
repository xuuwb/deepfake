from __future__ import annotations
import csv, json, random
from typing import List, Dict, Any, Tuple

def load_records(dataset_path: str) -> List[Dict[str, Any]]:
    path = dataset_path
    if path.endswith('.jsonl'):
        recs = []
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                recs.append({
                    "title": obj.get("title", ""),
                    "content": obj.get("content", ""),
                    "image_path": obj.get("image_path") or obj.get("image"),
                    "label": obj.get("label"),
                })
        return recs
    elif path.endswith('.csv'):
        recs = []
        with open(path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                recs.append({
                    "title": row.get("title", ""),
                    "content": row.get("content", ""),
                    "image_path": row.get("image_path") or row.get("image"),
                    "label": row.get("label"),
                })
        return recs
    else:
        raise ValueError(f"Unsupported dataset file: {path}")

def split_records(records: List[Dict[str, Any]], val_ratio: float, seed: int | None = None) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    n = len(records)
    if n == 0 or val_ratio <= 0:
        return records, []
    idx = list(range(n))
    if seed is not None:
        rnd = random.Random(seed)
        rnd.shuffle(idx)
    else:
        random.shuffle(idx)
    cut = max(1, int(n * val_ratio))
    val_idx = set(idx[:cut])
    train, val = [], []
    for i, r in enumerate(records):
        (val if i in val_idx else train).append(r)
    return train, val


