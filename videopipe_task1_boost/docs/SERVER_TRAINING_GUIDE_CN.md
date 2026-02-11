# RTX 5090 服务器训练指南 — VideoPipe Task1

**目标硬件**: RTX 5090 (32GB) / 16-core Xeon Gold 6459C / 90GB RAM / CUDA <= 13.0

---

## 1. 服务器环境设置

### 1.1 系统检查

```bash
# 验证 GPU
nvidia-smi
# 应显示: RTX 5090, 32GB, driver 580.76.05

# 验证 CUDA
nvcc --version
# 应显示 CUDA 版本 (12.x 或 13.x)

# 验证 CPU 和 RAM
nproc          # 应显示 16
free -h        # 应显示 ~90GB
df -h          # 检查磁盘空间
```

### 1.2 创建 Conda 环境

```bash
conda create -n vp python=3.10 -y
conda activate vp

# 验证 Python
python --version
```

### 1.3 安装依赖

```bash
#根据您的 CUDA 版本安装 PyTorch (查看 https://pytorch.org/get-started/locally/)
# 对于 CUDA 12.x:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 安装其他依赖
cd /root/workspace/videopipe_task1/videopipe_task1_boost
pip install -r requirements.txt

# 验证安装
python -c "
import torch
print(f'PyTorch: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
print(f'GPU: {torch.cuda.get_device_name(0)}')
print(f'VRAM: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB')
"
```

**decord 安装说明**: 如果 `pip install decord` 失败，请尝试:
```bash
pip install decord
# 如果失败:
conda install -c conda-forge decord
# 如果仍然失败，代码将回退使用 OpenCV (较慢但可用)
```

### 1.4 工作区布局

```bash
mkdir -p /root/workspace/videopipe_task1/data/qvpipe_raw
mkdir -p /root/workspace/videopipe_task1/data/qvpipe_meta
mkdir -p /root/workspace/videopipe_task1/data/qvpipe_cache/superimg
mkdir -p /root/workspace/videopipe_task1/outputs

# 可选: Sewer-ML 预训练数据
mkdir -p /root/workspace/videopipe_task1/data/sewer_ml
mkdir -p /root/workspace/videopipe_task1/data/sewer_ml_meta
```

### 1.5 上传数据

上传 QV-Pipe 数据到服务器。预期文件：

```
/root/workspace/videopipe_task1/data/qvpipe_raw/*.mp4          # 训练 + 测试视频
/root/workspace/videopipe_task1/data/qvpipe_meta/qvpipe_train.json     # 训练标注
/root/workspace/videopipe_task1/data/qvpipe_meta/qvpipe_test.json      # 测试视频列表
/root/workspace/videopipe_task1/data/qvpipe_meta/sample_submission.csv # 类别名称 + 测试 IDs
```

**快速数据检查**:
```bash
ls /root/workspace/videopipe_task1/data/qvpipe_raw/ | head -5
ls /root/workspace/videopipe_task1/data/qvpipe_raw/ | wc -l
cat /root/workspace/videopipe_task1/data/qvpipe_meta/qvpipe_train.json | python -c "import sys,json; d=json.load(sys.stdin); print(f'Train videos: {len(d)}')"
head -1 /root/workspace/videopipe_task1/data/qvpipe_meta/sample_submission.csv
```

---

## 2. 完整训练流程 (严格模式 — 无外部数据)

以下所有命令均在项目根目录下运行：
```bash
cd /root/workspace/videopipe_task1/videopipe_task1_boost
```

### 步骤 1: 构建清单 (Manifest)

```bash
python -m src.scripts.prepare_manifest --config configs/prepare_manifest.yaml
```

**如何确认是否正常工作**: 应打印 `Manifest generation completed:` 及路径。检查：
```bash
wc -l /root/workspace/videopipe_task1/data/qvpipe_meta/manifest_all.jsonl
cat /root/workspace/videopipe_task1/data/qvpipe_meta/class_map.json
cat /root/workspace/videopipe_task1/data/qvpipe_meta/manifest_stats.json
```

**健全性检查**:
- `manifest_stats.json` 应显示含训练和测试计数的 `split_counter`
- `class_map.json` 应有 `num_classes: 17` 和 17 个类别名称
- `label_freq` 大多数类别应有非零计数

### 步骤 2: 分折 (Split Folds)

```bash
python -m src.scripts.split_folds --config configs/split_folds.yaml
```

**如何确认是否正常工作**: 打印 `train: N, val: N, test: N`。检查：
```bash
cat /root/workspace/videopipe_task1/data/qvpipe_meta/folds/fold_stats.json
```

### 步骤 3: 缓存超图像 (Super-Images)

```bash
python -m src.scripts.cache_superimages --config configs/cache_superimages.yaml
```

**如何确认是否正常工作**:
- 进度条显示 `Caching super-images: XX% |████| XX/XX [ok: N, skip: N, fail: N]`
- `ok` 计数应稳步增加
- `fail` 应保持为 0 (或非常低)

**耗时**: 取决于视频数量和长度。粗略估计：使用 decord 和 8 个 worker，每个视频约 1-5 秒。500 个视频：约 2-10 分钟。

**检查结果**:
```bash
cat /root/workspace/videopipe_task1/data/qvpipe_cache/superimg/cache_summary.json
ls /root/workspace/videopipe_task1/data/qvpipe_cache/superimg/train/ | head -5
ls /root/workspace/videopipe_task1/data/qvpipe_cache/superimg/train/ | wc -l
```

### 步骤 4: 训练 RegNet+ 主模型

```bash
python -m src.scripts.train --config configs/train_regnet_main.yaml
```

**如何确认是否正常工作**:
- 前 ~30 秒：模型加载，数据集初始化，第一批次处理
- 您看到：`Epoch 1/40 [train]: XX% |████| XX/XX [loss: 0.XXX]`
- 每个 epoch 结束后：`Epoch 1 | train_loss=X.XXXXX val_loss=X.XXXXX val_mAP=X.XXXXX`
- `val_mAP` 应随 epoch 增加 (从 ~0.05 到 ~0.3-0.6 范围)

**如何预估剩余时间**:
- tqdm 每个 epoch 显示 `XX:XX<XX:XX` (已用时间 < r剩余时间)
- 总时间: `(remaining_time_per_epoch) * (remaining_epochs)`
- 示例: 如果 epoch 5/40 耗时 3 分钟，剩余 = 35 * 3 = ~105 分钟

**监控 GPU**:
```bash
# 在另一个终端中:
watch -n 2 nvidia-smi
# 应显示: GPU 利用率 80-100%, 显存 ~10-14 GB
```

**监控训练日志**:
```bash
# 在另一个终端中:
tail -f /root/workspace/videopipe_task1/outputs/regnet_main_superimg_mil_asl/train.log
```

**检查训练进度**:
```bash
cat /root/workspace/videopipe_task1/outputs/regnet_main_superimg_mil_asl/history.json | python -c "
import sys, json
h = json.load(sys.stdin)
for e in h:
    print(f\"Epoch {e['epoch']:2d} | loss={e['train_loss']:.5f} | val_loss={e['val_loss']:.5f} | val_mAP={e['val_mAP']:.5f}\")
"
```

**输出文件**:
```
outputs/regnet_main_superimg_mil_asl/
  best.ckpt            # 最佳模型 (EMA 权重)
  last.ckpt            # 最后一个 epoch (用于恢复)
  train.log            # 完整训练日志
  history.json         # 每 epoch 指标
  val_metrics_best.json    # 最佳 epoch 的每类 AP
  config_snapshot.yaml     # 冻结的配置，用于复现
```

### 步骤 5: 训练 Video Swin 辅助模型

```bash
python -m src.scripts.train --config configs/train_videoswin_aux.yaml
```

**注意**:
- 在 RegNet 训练完成后运行 (单 GPU)
- 比 RegNet 慢 (每批次需视频解码，无缓存)
- 默认 batch_size=2; 拥有 32GB 显存您可以尝试 `--set data.loader.batch_size=4`
- 默认 30 epochs

### 步骤 6: 验证集推理

```bash
# RegNet 验证集预测
python -m src.scripts.infer --config configs/infer_regnet_main.yaml \
    --set inference.split=val inference.pred_name=pred_regnet_main_val.csv

# Video Swin 验证集预测
python -m src.scripts.infer --config configs/infer_videoswin_aux.yaml \
    --set inference.split=val inference.pred_name=pred_videoswin_aux_val.csv
```

**检查**: 两个命令都打印 `mAP(val) = X.XXXXXX`

### 步骤 7: 搜索集成权重

```bash
python -m src.scripts.search_ensemble_weights --config configs/search_ensemble_weights.yaml
```

**输出**: 打印 `Best mAP=X.XXXXXX` 和 `Best weights=[w1, w2]`

使用发现的权重更新 `configs/ensemble.yaml`:
```bash
cat /root/workspace/videopipe_task1/outputs/ensemble/best_weights.json
```

### 步骤 8: 测试集推理 + 集成 + 提交

```bash
# 测试集预测
python -m src.scripts.infer --config configs/infer_regnet_main.yaml
python -m src.scripts.infer --config configs/infer_videoswin_aux.yaml

# 集成
python -m src.scripts.ensemble --config configs/ensemble.yaml

# 构建提交
python -m src.scripts.submit --config configs/submit.yaml
```

**最终检查**:
```bash
python -c "
import pandas as pd
sample = pd.read_csv('/root/workspace/videopipe_task1/data/qvpipe_meta/sample_submission.csv')
pred = pd.read_csv('/root/workspace/videopipe_task1/outputs/preds/pred_ensemble_test.csv')
id_col = sample.columns[0]
print(f'Sample rows: {len(sample)}, Pred rows: {len(pred)}')
print(f'ID match: {set(sample[id_col]) == set(pred[id_col])}')
cols = list(sample.columns[1:])
print(f'All columns present: {all(c in pred.columns for c in cols)}')
print(f'Prob in [0,1]: {((pred[cols] >= 0).all().all() and (pred[cols] <= 1).all().all())}')
"
```

---

## 3. 研究模式 (含 Sewer-ML 预训练)

如果比赛规则允许外部数据，请在步骤 4 之前添加 Sewer-ML 预训练：

```bash
# 构建 Sewer-ML 清单
python -m src.scripts.prepare_manifest --config configs/prepare_manifest_sewerml.yaml
python -m src.scripts.split_folds --config configs/split_folds_sewerml.yaml

# 在 Sewer-ML 上预训练 RegNet
python -m src.scripts.train --config configs/train_regnet_sewerml_pretrain.yaml

# 然后使用预训练模型进行 QV-Pipe 微调:
python -m src.scripts.train --config configs/train_regnet_main_from_sewerml.yaml

# 推理和提交使用 _from_sewerml 配置:
python -m src.scripts.infer --config configs/infer_regnet_main_from_sewerml.yaml --set inference.split=val inference.pred_name=pred_regnet_main_from_sewerml_val.csv
# ... (遵循与 strict 模式相同的模式)
```

---

## 4. 如何判断训练是否正常运行

### 绿旗 (好迹象)

| 指标 | 预期行为 |
|-----------|-------------------|
| `train_loss` | 在前 5-10 个 epoch 稳步下降 |
| `val_mAP` | 随 epoch 增加，最好通常在 epoch 20-35 |
| `val_loss` | 下降然后可能趋于平稳或略有上升 (过拟合) |
| GPU 利用率 | 训练期间 80-100%，验证期间下降 |
| GPU 显存 | 第一个 epoch 后稳定 (RegNet 10-14 GB, VideoSwin 12-16 GB) |
| tqdm 速度 | 各 epoch 的 `it/s` 速率一致 |
| `New best mAP` 消息 | 前 20 个 epoch 应出现多次 |

### 红旗 (问题)

| 指标 | 问题 | 解决方案 |
|-----------|---------|----------|
| `train_loss = NaN` | 梯度爆炸 | 降低 `lr`, 增加 `max_grad_norm` |
| `train_loss` 从不下降 | 标签可能错误 | 检查 `manifest_stats.json` 的 label_freq |
| `val_mAP` 停留在 0.0 | 全零标签 | 检查日志中的 encode_labels 警告 |
| `val_mAP` 在 epoch 1 后下降 | 学习率过高 | 降低 `lr` 2-5 倍 |
| CUDA OOM error | Batch 过大 | 降低 `batch_size`, 增加 `grad_accum_steps` |
| DataLoader 卡住 | num_workers 过高 | 降低 `num_workers` 至 4 或 2 |
| 训练非常慢 | 无 AMP 或 GPU 利用率低 | 检查 `amp: true`, 检查 `nvidia-smi` |

### 预期 mAP 范围 (粗略)

| 阶段 | val_mAP 范围 |
|-------|---------------|
| Epoch 1 (随机) | 0.02 - 0.08 |
| Epoch 5 | 0.10 - 0.25 |
| Epoch 15 | 0.25 - 0.45 |
| Epoch 30 (最佳) | 0.35 - 0.60 |
| 集成 | 比最佳单模型高 +2-5% |

---

## 5. 如何预估剩余时间

### 方法 1: tqdm 输出

每个 epoch 显示：
```
Epoch 5/40 [train]: 100%|████| 125/125 [02:30<00:00, 0.83it/s, loss=0.234]
Validation: 100%|████| 32/32 [00:20<00:00, 1.60it/s]
```

公式: `remaining_time = (epochs_total - current_epoch) * (train_time + val_time)`

### 方法 2: history.json

```bash
python -c "
import json, time
h = json.load(open('/root/workspace/videopipe_task1/outputs/regnet_main_superimg_mil_asl/history.json'))
if len(h) >= 2:
    # Estimate from log timestamps
    print(f'Completed epochs: {len(h)}')
    print(f'Remaining epochs: {40 - len(h)}')
    print(f'Latest val_mAP: {h[-1][\"val_mAP\"]:.5f}')
    print(f'Best val_mAP: {max(e[\"val_mAP\"] for e in h):.5f}')
"
```

### 方法 3: 训练日志时间戳

```bash
grep "Epoch" /root/workspace/videopipe_task1/outputs/regnet_main_superimg_mil_asl/train.log | tail -5
```

### 典型单 Epoch 时间 (RTX 5090, 32GB)

| 模型 | 预估单 Epoch 耗时 | 40 Epochs 总计 |
|-------|---------------|-----------------|
| RegNet+ (batch=4, cache) | ~2-4 分钟 | ~80-160 分钟 |
| Video Swin (batch=2) | ~5-10 分钟 | ~150-300 分钟 (30 epochs) |

---

## 6. 平稳训练技巧

### 6.1 使用 tmux/screen

始终在终端复用器中运行训练，以免 SSH 断开连接导致训练终止：

```bash
# 启动新 tmux 会话
tmux new -s train

# 在 tmux 内运行训练
conda activate vp
cd /root/workspace/videopipe_task1/videopipe_task1_boost
python -m src.scripts.train --config configs/train_regnet_main.yaml

# 分离: 按 Ctrl+B, 然后按 D
# 稍后重新连接:
tmux attach -t train
```

### 6.2 在单独终端监控 GPU

```bash
tmux new-window
watch -n 2 nvidia-smi
```

### 6.3 从中断恢复

如果训练中断 (SSH 掉线, OOM 等):

```bash
python -m src.scripts.train --config configs/train_regnet_main.yaml \
    --set resume.path=/root/workspace/videopipe_task1/outputs/regnet_main_superimg_mil_asl/last.ckpt
```

### 6.4 磁盘空间管理

```bash
# 检查磁盘使用情况
du -sh /root/workspace/videopipe_task1/data/
du -sh /root/workspace/videopipe_task1/outputs/

# 超图像缓存是最大的目录
du -sh /root/workspace/videopipe_task1/data/qvpipe_cache/

# 每个检查点约 50-100 MB
ls -lh /root/workspace/videopipe_task1/outputs/*/best.ckpt
```

对于 50GB 数据盘：
- QV-Pipe 原始视频：不定 (通常 5-20 GB)
- 超图像缓存：~5-15 GB (取决于视频数量)
- 检查点：每个模型 ~200 MB (best + last)
- 如果磁盘紧张，考虑扩容数据盘或降低缓存质量

### 6.5 Batch Size 调优

拥有 32GB 显存，您有很大空间。在第一个 epoch 完成且无 OOM 后：

```bash
# 检查训练期间实际 GPU 显存使用情况
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
```

如果显存使用 < 20GB, 尝试增加 batch size:
```bash
# RegNet: 尝试 batch_size=8, grad_accum_steps=1
python -m src.scripts.train --config configs/train_regnet_main.yaml \
    --set data.loader.batch_size=8 train.grad_accum_steps=1

# Video Swin: 尝试 batch_size=4
python -m src.scripts.train --config configs/train_videoswin_aux.yaml \
    --set data.loader.batch_size=4 train.grad_accum_steps=1
```

### 6.6 快速健全性运行

在全量训练前，进行 2 epoch 的测试运行以验证一切正常：

```bash
python -m src.scripts.train --config configs/train_regnet_main.yaml \
    --set train.epochs=2 scheduler.epochs=2 \
    experiment.output_dir=/root/workspace/videopipe_task1/outputs/test_run \
    experiment.name=test_run
```

检查：
- 无错误或崩溃
- `val_mAP` 已计算 (非 NaN)
- `best.ckpt` 和 `last.ckpt` 已创建
- GPU 显存使用稳定

然后删除测试运行并开始真实训练：
```bash
rm -rf /root/workspace/videopipe_task1/outputs/test_run
```

### 6.7 留意常见错误

| 错误 | 原因 | 修复 |
|-------|-------|-----|
| `ModuleNotFoundError: No module named 'decord'` | decord 未安装 | `pip install decord` 或 `conda install -c conda-forge decord` |
| `FileNotFoundError: Video not found` | data_root 路径错误 | 检查 `configs/*.yaml` 数据路径是否匹配实际文件位置 |
| `RuntimeError: CUDA out of memory` | Batch 过大 | 降低 `batch_size`, 增加 `grad_accum_steps` |
| `ValueError: No rows found for train_split` | 清单 split 不匹配 | 重新运行 `split_folds.py` |
| `KeyError: 'cache_dir'` | 缓存配置丢失 | 确保配置中设置了 `superimage.cache_dir` |
| 缓存中 `num_frames` 过时 | 清单构建后视频变动 | 重新运行 `prepare_manifest` + `split_folds` + `cache_superimages` |

### 6.8 日志记录最佳实践

```bash
# 保存完整控制台输出
python -m src.scripts.train --config configs/train_regnet_main.yaml 2>&1 | tee training_regnet.log

# 对于 Video Swin
python -m src.scripts.train --config configs/train_videoswin_aux.yaml 2>&1 | tee training_videoswin.log
```

---

## 7. 完整命令汇总 (可直接复制粘贴)

```bash
# === 环境设置 ===
conda activate vp
cd /root/workspace/videopipe_task1/videopipe_task1_boost

# === 步骤 1-3: 数据准备 ===
python -m src.scripts.prepare_manifest --config configs/prepare_manifest.yaml
python -m src.scripts.split_folds --config configs/split_folds.yaml
python -m src.scripts.cache_superimages --config configs/cache_superimages.yaml

# === 步骤 4: 训练 RegNet+ (主模型, ~80-160 分钟) ===
python -m src.scripts.train --config configs/train_regnet_main.yaml

# === 步骤 5: 训练 Video Swin (辅助模型, ~150-300 分钟) ===
python -m src.scripts.train --config configs/train_videoswin_aux.yaml

# === 步骤 6: 验证集推理 ===
python -m src.scripts.infer --config configs/infer_regnet_main.yaml \
    --set inference.split=val inference.pred_name=pred_regnet_main_val.csv
python -m src.scripts.infer --config configs/infer_videoswin_aux.yaml \
    --set inference.split=val inference.pred_name=pred_videoswin_aux_val.csv

# === 步骤 7: 寻找最佳集成权重 ===
python -m src.scripts.search_ensemble_weights --config configs/search_ensemble_weights.yaml

# === 步骤 8: 测试集推理 + 集成 + 提交 ===
python -m src.scripts.infer --config configs/infer_regnet_main.yaml
python -m src.scripts.infer --config configs/infer_videoswin_aux.yaml
python -m src.scripts.ensemble --config configs/ensemble.yaml
python -m src.scripts.submit --config configs/submit.yaml
```

---

## 8. 训练后检查清单

- [ ] 检查两个模型的 `best.ckpt` 是否存在
- [ ] 检查 val_mAP 是否合理 (> 0.3 for RegNet, > 0.2 for VideoSwin)
- [ ] 集成 mAP 是否高于单个模型
- [ ] 提交 CSV 的行数是否正确 (匹配 sample_submission)
- [ ] 所有概率值是否在 [0, 1] 之间
- [ ] 提交 zip 包是否有效: `unzip -t /root/workspace/videopipe_task1/outputs/submission/submission.zip`
