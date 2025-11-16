# -*- coding: utf-8 -*-
"""
Google Cloud Vision API 外部验证
export GOOGLE_APPLICATION_CREDENTIALS="/path/to/service-account.json"
"""
from google.cloud import vision
from typing import Dict, Any, List
import math

class ExternalVerifier:
    def __init__(self, threshold: float = 0.65):
        self.threshold = threshold
        try:
            self.client = vision.ImageAnnotatorClient()
            self.enabled = True
        except Exception:
            self.client = None
            self.enabled = False

    def _ocr_text(self, img_bytes: bytes) -> str:
        image = vision.Image(content=img_bytes)
        response = self.client.text_detection(image=image)
        if response.error.message:
            raise RuntimeError(response.error.message)
        texts = [t.description for t in response.text_annotations]
        return "\n".join(texts)

    def _reverse_image_search(self, img_bytes: bytes) -> List[str]:
        image = vision.Image(content=img_bytes)
        response = self.client.web_detection(image=image)
        if response.error.message:
            raise RuntimeError(response.error.message)
        wd = response.web_detection
        pages = wd.pages_with_matching_images or []
        return [p.url for p in pages]

    def verify(self, batch_images: List[bytes], batch_titles: List[str], batch_contents: List[str]) -> Dict[str, Any]:
        if not self.enabled:
            n = len(batch_titles)
            return {"results": [{"status": "unknown", "support_score": 0.5, "urls": []} for _ in range(n)]}

        results = []
        for img_b, title, content in zip(batch_images, batch_titles, batch_contents):
            try:
                ocr_text = self._ocr_text(img_b) or ""
                urls = self._reverse_image_search(img_b)
                text_hit = int((title and title in ocr_text) or (content and content[:20] in ocr_text))
                url_score = 1 - math.exp(-0.7 * len(urls))   # len(urls) 越多支持度越高, 上限趋近1
                support = 0.6 * url_score + 0.4 * text_hit   # 混合分
                support = max(0.0, min(1.0, support))
                status = "consistent" if support >= 0.6 else ("inconsistent" if support <= 0.35 else "unknown")
                results.append({"status": status, "support_score": support, "urls": urls})
            except Exception:
                results.append({"status": "unknown", "support_score": 0.5, "urls": []})
        return {"results": results}
