## 假新闻多模态检测（文本 + 图像）

这是一套我们在内部落地过的多模态检测管线，能在新闻场景下稳定跑通训练、推理和在线服务。文本与图像会做对齐打分，再与主干表征一起做分类。组件拆得比较细，方便替换和扩展。

- 训练/评估（PyTorch）
- CLI 单条与批量推理
- FastAPI 在线服务
- 可选接入 Google Cloud Vision 做外部一致性校验

### 目录结构

```
fake_news_detection/
  data/
    augment_image_api.py
    augment_text_gan.py
    dataloader.py
    preprocess.py
  inference/
    batch_infer.py
    cli_infer.py
  models/
    align_engine.py
    classifier.py
    distillation.py
    external_verifier.py
    fusion_classifier.py
    losses.py
    qwen_multimodal.py
  server/
    app.py
  train/
    config.py
    evaluate.py
    train.py
  utils/
    data_io.py
```

### 环境与安装

- Python 3.9+。装依赖：

```bash
pip install -r requirements.txt
```

- PyTorch/torchvision 请按你机器的 CUDA 版本从官网命令安装。只用 CPU 的话，`requirements.txt` 里的版本也能跑，只是慢。

- 如需外部验证，提前配置 Google Cloud Vision 凭据：

```bash
set GOOGLE_APPLICATION_CREDENTIALS=C:\path\to\service-account.json
# PowerShell 用法：$env:GOOGLE_APPLICATION_CREDENTIALS="C:\path\to\service-account.json"
```

### 数据准备

数据用 `.jsonl` 或 `.csv`，字段固定：

- `title`: 标题
- `content`: 正文
- `image_path` 或 `image`: 图像路径
- `label`: 类别（`Fake`/`Real` 等）

示例（JSONL，每行一条）：

```json
{"title": "示例标题", "content": "示例正文...", "image_path": "images/1.jpg", "label": "Fake"}
```

标签映射文件默认在 `data/label_mapping.json`，示例：

```json
{"Fake": 0, "Real": 1}
```

训练参数（路径、batch、lr、早停等）都在 `train/config.py`。

### 快速推理

- 单样本 CLI：

```bash
python inference/cli_infer.py --title "标题" --content "正文" --image path/to/img.jpg
```

- 批量推理（输入/输出都是 JSON）：

输入 JSON 数组格式：

```json
[
  {"title": "标题1", "content": "正文1", "image": "path/to/img1.jpg"},
  {"title": "标题2", "content": "正文2", "image": "path/to/img2.jpg"}
]
```

运行：

```bash
python inference/batch_infer.py --input data/samples.json --output outputs/predict.json
```

默认在对齐分较低时触发外部验证（若已配置），结果里会带上校验状态和证据 URL。

### 启动在线服务（FastAPI）

```bash
uvicorn server.app:app --host 0.0.0.0 --port 8000 --reload
```

- POST `/predict`：表单 `title`、`content`、`image`（二进制文件）。
- POST `/batch_predict`：表单 `titles`（多值）、`contents`（多值）、`images`（多文件），三者数量要一致。

返回示例：

```json
{
  "label": "Real",
  "prob": 0.91,
  "scores": {
    "semantic": 0.72,
    "emotion": 0.55,
    "temporal": 0.61,
    "spatial": 0.64,
    "final_align": 0.69,
    "support": 0.80
  },
  "external": {"status": "consistent", "urls": ["https://..."]}
}
```

### 训练

1) 在 `train/config.py` 设置数据路径（`dataset_path` 指向你的 `.jsonl` 或 `.csv`）。

2) 执行训练：

```bash
python train/train.py
```

训练流程：

- `EncoderAbstraction` 提取文本/图像表征（优先 Qwen2.5-VL，回退 CLIP）
- `FourWayAligner` 计算语义/情感/时间/空间/最终对齐分
- 将 6 个对齐/支持特征与主干拼接做二分类或多分类
- 支持蒸馏与早停，产出 `outputs/last.pt` 和 `outputs/best.pt`

环境变量（可选）：

- `QWEN_VL_NAME`：Qwen 模型名（默认 `Qwen/Qwen2.5-VL-14B-Instruct`）
- `CLIP_NAME`：CLIP 模型名（默认 `openai/clip-vit-base-patch32`）

### 数据清洗与增强（data/）

- 预处理：`data/preprocess.py`
  - 清理 HTML、重复空白、异常字符；可选分句/截断
  - 用法：

```bash
python data/preprocess.py --in data/raw.jsonl --out data/clean.jsonl \
  --min_len 8 --max_len 4096 --strip_html
```

- 数据读取：`data/dataloader.py`
  - 统一打包 `title/content/image_path/label`，支持 `.jsonl`/`.csv`
  - 训练/推理共用，避免字段不一致

- 文本增强：`data/augment_text_gan.py`
  - 同义改写、噪声注入，控制比例与强度
  - 用法：

```bash
python data/augment_text_gan.py --in data/clean.jsonl --out data/aug_text.jsonl \
  --ratio 0.3 --noise_level 0.2
```

- 图像增强：`data/augment_image_api.py`
  - 翻转、裁剪、色彩抖动；可接外部 API
  - 用法：

```bash
python data/augment_image_api.py --in images/ --out images_aug/ \
  --flip --color_jitter --crop 224
```

建议：raw → preprocess →（可选）text/image augment → 划分训练/验证。

### 知识蒸馏（可选）

- 实现：`models/distillation.py`，与监督学习并行
- 形式：teacher → student；支持 logits 蒸馏与中间层对齐
- 总损失：监督损失与蒸馏损失加权和
- 开启：在 `train/config.py` 设置

```python
enable_distillation = True
teacher_model_name = "Qwen/Qwen2.5-VL-14B-Instruct"  # 或你的 teacher
distill_alpha = 0.5   # 监督损失权重
distill_beta = 0.5    # 蒸馏损失权重
temperature = 2.0
```

- 产物：`outputs/last.pt`、`outputs/best.pt` 为 student 权重

### 外部验证

- 对齐分低于阈值时会调用 Google Cloud Vision。
- 未配置或不可用时自动降级为 `status=unknown`、`support_score=0.5`，主流程继续。