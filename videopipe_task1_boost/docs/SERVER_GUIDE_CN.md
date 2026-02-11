# VideoPipe Task1 服务器全流程实战指南 (RTX 5090 版)

本指南针对 **RTX 5090** 服务器环境量身定制，涵盖从环境配置、数据处理、后台持久化运行 (`tmux`)、双模型训练到最终提交的完整工作流。

**策略变更确认**：
-   **模式**：Strict (仅使用官方数据，**无** Sewer-ML 预训练)。
-   **模型架构**：`RegNet+ (主)` + `Video Swin (辅)` 双流集成，最大化利用 5090 算力。

---

## 1. 初始环境与数据准备

### 步骤 1.1：配置 Conda 环境

```bash
# 激活 conda
source /root/miniconda3/etc/profile.d/conda.sh

# 创建并激活环境
conda create -n vp_task1 python=3.10 -y
conda activate vp_task1

# 安装依赖
cd /root/autodl-tmp/videopipe_task1/code/videopipe_task1_boost
pip install --upgrade pip
pip install -r requirements.txt
```

### 步骤 1.2：自动化数据解压与配置

执行我提供的自动化脚本，它会完成解压、移动文件和生成 `sample_submission.csv`：

```bash
cd /root/autodl-tmp/videopipe_task1/code/videopipe_task1_boost
chmod +x server_setup_data.sh
./server_setup_data.sh
```

### 步骤 1.3：修正配置文件路径

确保所有 config 文件指向您的 `autodl-tmp` 路径：

```bash
python fix_paths.py
```

---

## 2. 关键工具：使用 `tmux` 保持后台运行

**非常重要**：在服务器上训练耗时较长，如果 SSH 断开，任务会终止。请务必使用 `tmux`。

### 2.1 常用 Tmux 命令

-   **新建会话** (建议为每个任务建一个)：
    ```bash
    tmux new -s train
    ```
-   **放入后台** (Detach)：
    -   按下 `Ctrl + B`，松开，然后快速按 `D`。
    -   此时您会回到主终端，但训练仍在后台继续。
-   **回到会话** (Attach)：
    -   您提到使用的是 `vp` 这个名字，或者上面的 `train`：
    ```bash
    tmux attach -t train
    # 或者您之前的
    tmux attach -t vp
    ```
-   **查看所有会话**：
    ```bash
    tmux ls
    ```

---

## 3. 训练流程 (RegNet+ & Video Swin)

### 阶段 A: 数据预处理与缓存

```bash
# 1. 生成数据清单
python -m src.scripts.prepare_manifest --config configs/prepare_manifest.yaml

# 2. 划分交叉验证折 (Folds)
python -m src.scripts.split_folds --config configs/split_folds.yaml

# 3. 缓存超图像 (Super-Image)
# 5090 解码速度极快，这一步能极大加速 RegNet 训练
python -m src.scripts.cache_superimages --config configs/cache_superimages.yaml
```

### 阶段 B: 训练 RegNet+ (主模型)

**执行策略提示**：
如果您只有 **一张** 5090 显卡，请 **不要** 同时运行阶段 B 和阶段 C。
推荐顺序：先完成阶段 B (RegNet)，因为它训练快；然后再运行阶段 C (Video Swin)。
虽然 5090 很强，但这两种模型同时训练极易导致显存溢出 (OOM) 或速度大幅变慢。

**5090 优化配置建议**：
在 `configs/train_regnet_main.yaml` 中，您可以大胆设置：
-   `data.loader.batch_size`: **16** 或 **32** (默认4)
-   `data.loader.num_workers`: **12** (加速数据读取)

**运行命令 (带日志记录)**：

```bash
# 确保在 tmux 会话中运行
# 使用 tee 命令将日志同时输出到屏幕和文件
python -m src.scripts.train --config configs/train_regnet_main.yaml 2>&1 | tee logs_regnet_train.txt
```

### 阶段 C: 训练 Video Swin (辅助模型)

这是提升分数的关键。Video Swin 显存占用较高，无预缓存，IO 压力大。

**5090 优化配置建议**：
在 `configs/train_videoswin_aux.yaml` 中：
-   `data.loader.batch_size`: **8** 或 **12** (默认2，Swin 很吃显存，小心 OOM)
-   `data.loader.num_workers`: **8**

**运行命令**：

```bash
python -m src.scripts.train --config configs/train_videoswin_aux.yaml 2>&1 | tee logs_videoswin_train.txt
```

---

## 4. 验证、集成与提交

当两个模型都训练完毕（通常各 40 epochs）后：

### 4.1 验证集推理

```bash
# RegNet
python -m src.scripts.infer --config configs/infer_regnet_main.yaml \
    --set inference.split=val inference.pred_name=pred_regnet_val.csv 2>&1 | tee logs_infer_regnet_val.txt

# Video Swin
python -m src.scripts.infer --config configs/infer_videoswin_aux.yaml \
    --set inference.split=val inference.pred_name=pred_videoswin_aux_val.csv 2>&1 | tee logs_infer_swin_val.txt
```

### 4.2 搜索最佳集成权重

此脚本会自动寻找两个模型结果的最佳加权比例：

```bash
python -m src.scripts.search_ensemble_weights --config configs/search_ensemble_weights.yaml
```

*注意：脚本会输出最佳权重（例如 `[0.6, 0.4]`），请记住或更新到 `configs/ensemble.yaml` 中。*

### 4.3 全流程提交

```bash
# 1. 测试集推理 - RegNet
python -m src.scripts.infer --config configs/infer_regnet_main.yaml \
    --set inference.split=test inference.pred_name=pred_regnet_test.csv

# 2. 测试集推理 - Video Swin
python -m src.scripts.infer --config configs/infer_videoswin_aux.yaml \
    --set inference.split=test inference.pred_name=pred_videoswin_aux_test.csv

# 3. 集成 (Ensemble)
python -m src.scripts.ensemble --config configs/ensemble.yaml

# 4. 打包提交
python -m src.scripts.submit --config configs/submit.yaml
```

提交文件位于：`outputs/submission/`

---

## 5. 详细调试与日志查看指南

### 5.1 如何实时监控

在训练过程中，您应该开启**第二个终端窗口** (或 tmux 的第二个 pane)：

1.  **监控 GPU 和显存**：
    ```bash
    watch -n 1 nvidia-smi
    ```
    -   *关注点*：显存是否已满？(如果没满，可以增大 batch_size)。GPU 利用率是否接近 100%？(如果很低，说明 CPU 数据读取是瓶颈，增加 num_workers)。

2.  **监控训练进度 (如果不显示在主屏)**：
    ```bash
    tail -f logs_regnet_train.txt
    ```

### 5.2 如何查看历史曲线

训练脚本会自动生成 `history.json`。您可以用这行命令快速查看 mAP 变化趋势：

```bash
cat outputs/regnet_main_superimg_mil_asl/history.json | python -c "
import sys, json
data = json.load(sys.stdin)
print(f'{'Epoch':<5} | {'Train Loss':<10} | {'Val mAP':<8}')
print('-'*30)
for e in data:
    print(f'{e['epoch']:<5} | {e['train_loss']:.4f}     | {e['val_mAP']:.4f}')
"
```

### 5.3 常见报错解决

1.  **CUDA Out of Memory (OOM)**
    -   **现象**：程序崩溃，报错提示显存不足。
    -   **解决**：在 yaml 配置文件中减小 `batch_size`。例如从 32 降到 16。

2.  **DataLoader worker exited unexpectedly**
    -   **现象**：共享内存不足或 CPU 错误。
    -   **解决**：减小 `num_workers`，或者临时设置 `num_workers: 0` (单线程，便于调试错误信息)。

3.  **FileNotFoundError**
    -   **现象**：找不到视频或 json。
    -   **解决**：99% 是路径配置问题。检查 `configs/` 下的 yaml 文件，确保 `data_root` 是 `/root/autodl-tmp/videopipe_task1/data/qvpipe_raw`。

---

## 6. 5090 性能压榨总结

| 调整项 | 建议值 (5090) | 说明 |
| :--- | :--- | :--- |
| **混合精度** | `amp: true` | 默认开启，保持即可。 |
| **Batch Size** | `16` - `64` | 起始设为 16，如果显存空闲多，继续加倍，直到 OOM 边缘。大 Batch 通常能稳定梯度。 |
| **Num Workers** | `8` - `16` | 只要 CPU 核心够，尽量调大，防止 GPU 等待数据。 |
| **编译模式** | (进阶) | 如有 PyTorch 2.x，可在代码中加 `torch.compile(model)`，提升 20%+ 速度。 |
