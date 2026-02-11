# VideoPipe Task1 全流程操作手册

本手册涵盖了您要求的完整执行路径：

1. RegNet+ 的 Sewer-ML 预训练
2. RegNet+ 超图像多实例学习 (MIL) 的 QV-Pipe 微调
3. QV-Pipe Video Swin 训练
4. 集成 + 提交打包

所有命令均假设是在 Linux 服务器环境下，并且您在以下目录运行：

```bash
cd /root/workspace/videopipe_task1/videopipe_task1_boost
```

## 0. 规则和范围检查

- 您目前处于 research/boost 模式，使用外部数据 (Sewer-ML)。
- 如果您计划提交到禁止使用额外数据的严格榜单 (strict leaderboard)，此流程可能违反赛道规则。
- 请保留两条实验线：
  - `strict`: 无 Sewer-ML 预训练
  - `research`: 含 Sewer-ML 预训练

## 1. 服务器选择

根据您当前的计划，推荐配置：

- GPU: `1 x 24GB` 最低 (`RTX 4090/A10/L40` 首选)
- CPU: `8+ vCPU`
- RAM: `32GB+`
- Disk: `250GB+` (用于视频 + 缓存 + 检查点)

如果只有一张 GPU，请不要同时运行 RegNet 微调和 Video Swin 训练。
请按顺序运行它们。

## 2. 服务器环境设置

### 2.1 Conda 环境

```bash
conda create -n vp_task1 python=3.10 -y
conda activate vp_task1
python -V
```

### 2.2 安装依赖

```bash
pip install --upgrade pip
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## 3. 工作区和数据布局

创建如下布局：

```text
/root/workspace/videopipe_task1/
  videopipe_task1_boost/
  data/
    qvpipe_raw/
    qvpipe_meta/
    qvpipe_cache/
      superimg/
    sewer_ml/
    sewer_ml_meta/
  outputs/
```

命令：

```bash
mkdir -p /root/workspace/videopipe_task1/data/qvpipe_raw
mkdir -p /root/workspace/videopipe_task1/data/qvpipe_meta
mkdir -p /root/workspace/videopipe_task1/data/qvpipe_cache/superimg
mkdir -p /root/workspace/videopipe_task1/data/sewer_ml
mkdir -p /root/workspace/videopipe_task1/data/sewer_ml_meta
mkdir -p /root/workspace/videopipe_task1/outputs
```

## 4. 数据获取清单

### 4.1 QV-Pipe (Task1)

从挑战赛/CodaLab 页面下载并放置：

- 训练标注 json
- 测试列表 json
- 提交示例 csv
- 原始 训练/测试 视频

预期示例：

```text
/root/workspace/videopipe_task1/data/qvpipe_meta/qvpipe_train.json
/root/workspace/videopipe_task1/data/qvpipe_meta/qvpipe_test.json
/root/workspace/videopipe_task1/data/qvpipe_meta/sample_submission.csv
/root/workspace/videopipe_task1/data/qvpipe_raw/*.mp4
```

### 4.2 Sewer-ML

准备：

- 图像文件位于 `/root/workspace/videopipe_task1/data/sewer_ml/...`
- 元数据 csv:
  - 推荐路径: `/root/workspace/videopipe_task1/data/sewer_ml_meta/train_labels.csv`

支持的 csv 格式：

1. `image_id,file_name,labels,split`  
   `labels` 可以是像 `CRACK ROOT` 这样的多标签字符串。

2. one-hot 列, 例如 `image_id,file_name,split,CRACK,ROOT,...`  
   然后在 `configs/prepare_manifest_sewerml.yaml` 中设置 `label_cols`。

## 5. 构建 Sewer-ML 清单和分折 (Folds)

首先编辑配置：

- `configs/prepare_manifest_sewerml.yaml`
- `configs/split_folds_sewerml.yaml`

运行：

```bash
python -m src.scripts.prepare_manifest --config configs/prepare_manifest_sewerml.yaml
python -m src.scripts.split_folds --config configs/split_folds_sewerml.yaml
```

健全性检查 (Sanity check)：

```bash
python - <<'PY'
import json, pathlib
p = pathlib.Path('/root/workspace/videopipe_task1/data/sewer_ml_meta/class_map.json')
print('class_map_exists:', p.exists())
if p.exists():
    d = json.load(open(p))
    print('num_classes:', d['num_classes'])
PY
```

## 6. RegNet+ Sewer-ML 预训练

编辑：

- `configs/train_regnet_sewerml_pretrain.yaml`

运行：

```bash
python -m src.scripts.train --config configs/train_regnet_sewerml_pretrain.yaml
```

预期产物：

```text
/root/workspace/videopipe_task1/outputs/regnet_sewerml_pretrain/best.ckpt
```

## 7. 构建 QV-Pipe 清单、分折和超图像缓存

编辑：

- `configs/prepare_manifest.yaml`
- `configs/split_folds.yaml`
- `configs/cache_superimages.yaml`

运行：

```bash
python -m src.scripts.prepare_manifest --config configs/prepare_manifest.yaml
python -m src.scripts.split_folds --config configs/split_folds.yaml
python -m src.scripts.cache_superimages --config configs/cache_superimages.yaml
```

检查缓存：

```bash
find /root/workspace/videopipe_task1/data/qvpipe_cache/superimg -type f | head
```

## 8. RegNet+ 在 QV-Pipe 上微调 (基于 Sewer-ML 骨干网络)

编辑：

- `configs/train_regnet_main_from_sewerml.yaml`

关键字段：

- `init_weights.path` 应指向预训练的 `best.ckpt`
- `init_weights.mode: backbone_only`

运行：

```bash
python -m src.scripts.train --config configs/train_regnet_main_from_sewerml.yaml
```

## 9. Video Swin 在 QV-Pipe 上训练

编辑：

- `configs/train_videoswin_aux.yaml`

运行：

```bash
python -m src.scripts.train --config configs/train_videoswin_aux.yaml
```

单 GPU 注意事项：

- 请按顺序运行步骤 8 和步骤 9。
- 如果必须重叠运行，请使用非常小的 batch size 并接受严重的运行速度变慢。

## 10. 验证集推理和集成权重搜索

### 10.1 生成验证集预测

```bash
python -m src.scripts.infer --config configs/infer_regnet_main_from_sewerml.yaml --set inference.split=val inference.pred_name=pred_regnet_main_from_sewerml_val.csv
python -m src.scripts.infer --config configs/infer_videoswin_aux.yaml --set inference.split=val inference.pred_name=pred_videoswin_aux_val.csv
```

### 10.2 搜索最佳集成权重

```bash
python -m src.scripts.search_ensemble_weights --config configs/search_ensemble_weights_from_sewerml.yaml
cat /root/workspace/videopipe_task1/outputs/ensemble/best_weights_from_sewerml.json
```

使用发现的权重更新 `configs/ensemble_from_sewerml.yaml`。

## 11. 测试集推理、集成和提交

### 11.1 测试集预测

```bash
python -m src.scripts.infer --config configs/infer_regnet_main_from_sewerml.yaml --set inference.split=test inference.pred_name=pred_regnet_main_from_sewerml_test.csv
python -m src.scripts.infer --config configs/infer_videoswin_aux.yaml --set inference.split=test inference.pred_name=pred_videoswin_aux_test.csv
```

### 11.2 集成

```bash
python -m src.scripts.ensemble --config configs/ensemble_from_sewerml.yaml
```

### 11.3 构建提交 zip 包

```bash
python -m src.scripts.submit --config configs/submit_from_sewerml.yaml
```

预期产物：

```text
/root/workspace/videopipe_task1/outputs/submission/submission_from_sewerml.zip
```

## 12. 提交前预检查

在上传之前，运行：

```bash
python - <<'PY'
import pandas as pd
sample = pd.read_csv('/root/workspace/videopipe_task1/data/qvpipe_meta/sample_submission.csv')
pred = pd.read_csv('/root/workspace/videopipe_task1/outputs/preds/pred_ensemble_from_sewerml_test.csv')
id_col = sample.columns[0]
print('sample_rows:', len(sample), 'pred_rows:', len(pred))
print('id_match:', set(sample[id_col]) == set(pred[id_col]))
cols = sample.columns[1:]
print('all_cols_present:', all(c in pred.columns for c in cols))
print('prob_in_range:', ((pred[cols] >= 0).all().all() and (pred[cols] <= 1).all().all()))
PY
```

## 13. 有用的重启/恢复命令

恢复任何中断的运行：

```bash
python -m src.scripts.train --config configs/train_regnet_main_from_sewerml.yaml --set resume.path=/root/workspace/videopipe_task1/outputs/regnet_main_superimg_mil_asl_from_sewerml/last.ckpt
```

## 14. 单 GPU 推荐运行顺序

1. Sewer-ML 清单 + 分折
2. Sewer-ML 预训练
3. QV 清单 + 分折 + 缓存
4. RegNet 微调
5. Video Swin 训练
6. 验证集推理 + 权重搜索
7. 测试集推理 + 集成 + 提交
