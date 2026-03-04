# VideoPipe Task 1 — 完整运行指南 (Run Guide)

> **目标**：从零开始在 AutoDL 服务器上完成所有训练、推理和集成。
> **硬件要求**：1× RTX 5090 (32GB) 或同等级 GPU，≥90GB RAM，≥200GB 磁盘

---

## 1. 项目部署到服务器

### 方式 A：Git Clone（推荐）

```bash
cd /root/autodl-tmp/videopipe_task1
git clone <你的仓库URL> videopipe_task1_boost
cd videopipe_task1_boost
```

### 方式 B：手动上传

```bash
# 本地打包
# Windows: 右键 videopipe_task1_boost 文件夹 → 压缩为 zip

# 上传到服务器后解压
cd /root/autodl-tmp/videopipe_task1
unzip videopipe_task1_boost.zip
cd videopipe_task1_boost
```

---

## 2. 路径修正

配置文件默认使用 `/root/workspace/videopipe_task1/`，AutoDL 需要替换为 `/root/autodl-tmp/videopipe_task1/`。

```bash
python fix_paths.py
```

验证修正结果：
```bash
grep -r "/root/workspace/" configs/ | head -5
# 应该没有输出（全部都已替换为 autodl-tmp）
```

---

## 3. 环境安装

```bash
pip install -r requirements.txt
```

**关键依赖**：`torch>=2.0`, `timm>=0.9`, `albumentations`, `decord`, `pandas`, `scikit-learn`

如果 HuggingFace 下载受限：
```bash
export HF_ENDPOINT=https://hf-mirror.com
```

---

## 4. 数据准备

### 4.1 确认数据位置

```
/root/autodl-tmp/videopipe_task1/data/
├── qvpipe_raw/         # 原始视频文件
├── qvpipe_meta/        # 元数据
│   ├── class_map.json
│   └── folds/
│       └── manifest_folded.jsonl
└── qvpipe_cache/       # SuperImage 缓存（待生成）
```

### 4.2 生成元数据（如未生成）

```bash
python -m src.scripts.prepare_manifest --config configs/prepare_manifest.yaml
python -m src.scripts.split_folds --config configs/split_folds.yaml
```

### 4.3 生成 3×3 SuperImage 缓存

> [!IMPORTANT]
> 旧的 5×5 缓存（`superimg/`）与新的 3×3 配置**不兼容**，必须重新生成到 `superimg_3x3/`。

```bash
python -m src.scripts.cache_superimages \
    --config configs/cache_superimages.yaml \
    --set \
      output_dir=/root/autodl-tmp/videopipe_task1/data/qvpipe_cache/superimg_3x3 \
      sampling.frames_per_super=9 \
      sampling.grid_rows=3 \
      sampling.grid_cols=3 \
      sampling.tile_size=256 \
      sampling.input_size=768 \
      sampling.window_size=null \
      sampling.num_instances=1 \
    2>&1 | tee logs_cache_3x3.txt
```

**预计时间**：~30 分钟

---

## Phase 0：排障验证

### 5.1 标签检查

```bash
python - <<'PY'
import json
from pathlib import Path
from collections import Counter
p = Path('/root/autodl-tmp/videopipe_task1/data/qvpipe_meta/class_map.json')
m = Path('/root/autodl-tmp/videopipe_task1/data/qvpipe_meta/folds/manifest_folded.jsonl')
print('class_map_exists:', p.exists())
print('manifest_exists:', m.exists())
if p.exists():
    d = json.load(open(p, 'r', encoding='utf-8'))
    print('num_classes:', d.get('num_classes'))
    print('class_names:', d.get('class_names'))
if m.exists():
    rows = [json.loads(l) for l in open(m, 'r', encoding='utf-8')]
    for sp in ['train','val','test']:
        x = [r for r in rows if r.get('split') == sp]
        zero = sum(1 for r in x if len(r.get('label_indices', [])) == 0)
        print(f"{sp}: count={len(x)}, zero_label={zero}")
PY
```

### 5.2 缓存检查

```bash
python - <<'PY'
from pathlib import Path
base = Path('/root/autodl-tmp/videopipe_task1/data/qvpipe_cache/superimg_3x3')
for sp in ['train','val','test']:
    p = base / sp
    n = sum(1 for _ in p.rglob('*.jpg')) if p.exists() else 0
    print(f"{sp}: {n} cached images")
PY
```

### 5.3 冒烟测试（3 epoch）

```bash
HF_ENDPOINT=https://hf-mirror.com python -m src.scripts.train \
    --config configs/train_regnet_main.yaml \
    --set train.epochs=3 train.save_interval=0 \
    2>&1 | tee logs_smoke_test.txt
```

检查：
- `nvidia-smi`：VRAM < 30GB ✅
- mAP 在 3 epoch 内有上升趋势 ✅

**如果 OOM**，依次尝试：
1. `--set data.loader.batch_size=4 data.loader.val_batch_size=4 train.grad_accum_steps=8`
2. `--set data.superimage.tile_size=192 data.superimage.input_size=576`

---

## Phase 1：RegNet-080 主模型训练

```bash
HF_ENDPOINT=https://hf-mirror.com python -m src.scripts.train \
    --config configs/train_regnet_main.yaml \
    2>&1 | tee logs_phase1_train.txt
```

**预计时间**：30 epochs ≈ 4–8 小时

**监控**：
```bash
# 另一个终端
watch -n 30 nvidia-smi
tail -f logs_phase1_train.txt | grep "val_mAP"
```

**里程碑**：val mAP ≥ 55 → 继续 Phase 2；< 45 → 检查数据/backbone

---

## Phase 2：DINOv2 + ML-Decoder 训练

```bash
HF_ENDPOINT=https://hf-mirror.com python -m src.scripts.train \
    --config configs/train_dinov2_mldecoder.yaml \
    2>&1 | tee logs_phase2_dinov2.txt
```

**预计时间**：30 epochs ≈ 1–2 小时（冻结 backbone 极快）

---

## Phase 3：Video Swin-B 训练

```bash
HF_ENDPOINT=https://hf-mirror.com python -m src.scripts.train \
    --config configs/train_videoswin_aux.yaml \
    2>&1 | tee logs_phase3_videoswin.txt
```

**预计时间**：30 epochs ≈ 6–10 小时

---

## Phase 4：集成与后处理

### 8.1 验证集推理

```bash
# RegNet
python -m src.scripts.infer \
    --config configs/infer_regnet_main.yaml \
    --set inference.split=val inference.pred_name=pred_regnet_val.csv

# DINOv2
python -m src.scripts.infer \
    --config configs/infer_dinov2_mldecoder.yaml \
    --set inference.split=val inference.pred_name=pred_dinov2_val.csv

# Video Swin
python -m src.scripts.infer \
    --config configs/infer_videoswin_aux.yaml \
    --set inference.split=val inference.pred_name=pred_videoswin_val.csv
```

### 8.2 搜索集成权重

```bash
python -m src.scripts.search_ensemble_weights \
    --config configs/search_ensemble_weights.yaml
```

### 8.3 测试集推理

```bash
python -m src.scripts.infer \
    --config configs/infer_regnet_main.yaml \
    --set inference.split=test inference.pred_name=pred_regnet_test.csv

python -m src.scripts.infer \
    --config configs/infer_dinov2_mldecoder.yaml \
    --set inference.split=test inference.pred_name=pred_dinov2_test.csv

python -m src.scripts.infer \
    --config configs/infer_videoswin_aux.yaml \
    --set inference.split=test inference.pred_name=pred_videoswin_test.csv
```

### 8.4 集成

```bash
python -m src.scripts.ensemble --config configs/ensemble.yaml
```

### 8.5 类别阈值优化（可选）

```bash
python -m src.scripts.optimize_thresholds \
    --pred_csv /root/autodl-tmp/videopipe_task1/outputs/preds/pred_regnet_val.csv \
    --manifest_path /root/autodl-tmp/videopipe_task1/data/qvpipe_meta/folds/manifest_folded.jsonl \
    --class_map_path /root/autodl-tmp/videopipe_task1/data/qvpipe_meta/class_map.json \
    --output_json /root/autodl-tmp/videopipe_task1/outputs/optimal_thresholds.json
```

### 8.6 提交

```bash
python -m src.scripts.submit --config configs/submit.yaml
```

---

## 常见问题

### OOM（显存不足）

按优先级依次降级：
1. `batch_size: 4` + `grad_accum_steps: 8`
2. `tile_size: 192` + `input_size: 576`
3. `backbone.name: regnety_040`

### HuggingFace 下载超时

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

### 训练中断后恢复

```bash
# 使用 last.ckpt 恢复（如果训练脚本支持 --resume）
python -m src.scripts.train \
    --config configs/train_regnet_main.yaml \
    --set train.resume=/root/autodl-tmp/videopipe_task1/outputs/regnet080_superimg_3x3_v1/last.ckpt
```

### 查看训练进度

```bash
tail -f logs_phase1_train.txt | grep -E "epoch|mAP|loss"
```

---

## 时间估算总表

| 阶段 | 操作 | 预计时间 |
|:---|:---|:---|
| 部署+环境 | clone + pip install | ~10 min |
| 路径修正 | fix_paths.py | ~1 min |
| 数据准备 | 缓存生成 | ~30 min |
| Phase 0 | 排障 + 冒烟 | ~15 min |
| Phase 1 | RegNet-080 训练 | ~4–8h |
| Phase 2 | DINOv2 训练 | ~1–2h |
| Phase 3 | Video Swin-B 训练 | ~6–10h |
| Phase 4 | 推理+集成+提交 | ~1–2h |
| **总计** | | **~14–24h** |

> **提示**：Phase 1 → 2 → 3 建议在同一次 AutoDL 计费周期内连续执行。
> Phase 2 可以在 Phase 1 训练期间准备，Phase 1 完成后直接接续。
