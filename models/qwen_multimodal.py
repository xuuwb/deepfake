import torch
from transformers import AutoTokenizer, AutoModelForVision2Seq

class Qwen25VLWrapper:
    def __init__(self, model_name="Qwen/Qwen2.5-VL-14B-Instruct", device="cuda:0"):
        self.device = device if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.model = AutoModelForVision2Seq.from_pretrained(
            model_name, torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32, trust_remote_code=True
        ).to(self.device).eval()

    def text_encode(self, texts: list[str]) -> torch.Tensor:
        """输入文本列表 -> 向量表示"""
        tokens = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=True).to(self.device)
        with torch.no_grad():
            outputs = self.model.language_model(**tokens, output_hidden_states=True)
            hidden = outputs.hidden_states[-1].mean(dim=1)  # [B, D]
        return hidden

    def image_encode(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """输入像素张量 [B,3,H,W] -> 向量表示"""
        with torch.no_grad():
            outputs = self.model.vision_model(pixel_values)
            hidden = outputs.pooler_output  # [B, D]
        return hidden
