CONFIG = {
    "batch_size": 8,
    "img_size": 224,
    "shuffle": True,
    "lr": 1e-4,
    "epochs": 3,
    "max_len": 256,
    "device": "cuda:0",
    "align_threshold": 0.65,
    "num_classes": 2,
    # 复现 & 输出
    "seed": 42,
    "output_dir": "outputs",
    "save_best": True,
    # 性能相关
    "num_workers": 4,
    "pin_memory": True,
    "use_amp": True,
    "persistent_workers": True,
    "grad_clip_norm": 1.0,
    # 本地数据集
    "dataset_path": "data/train.jsonl",  # 支持 .jsonl 或 .csv
    "label_mapping_path": "data/label_mapping.json",
    # 归一化
    "norm_mean": [0.485, 0.456, 0.406],
    "norm_std": [0.229, 0.224, 0.225],
    # 采样与划分
    "use_weighted_sampler": False,
    "val_ratio": 0.1,
    # 训练策略
    "use_onecycle": True,
    "warmup_ratio": 0.05,
    "grad_accum_steps": 1,
    # 编码器
    "freeze_encoder": True,
    # 评估/早停
    "eval_every_epoch": 1,
    "early_stop_patience": 3,
    # 外部验证器
    "external_verifier_enable": True,
    "external_verifier_start_epoch": 2,
    # 知识蒸馏
    "distill_enable": False,
    "distill_alpha": 0.5,
    "distill_temperature": 2.0,
    "distill_start_epoch": 1,
    "teacher_checkpoint": "",  # 可选：路径到 best.pt/last.pt
}
