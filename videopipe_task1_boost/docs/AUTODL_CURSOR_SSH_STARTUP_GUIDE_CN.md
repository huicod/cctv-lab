# AutoDL + Cursor SSH 从零开始实战手册（VideoPipe Task1 Boost）

> 适用对象：第一次上云训练、第一次用 Cursor SSH、第一次用 tmux 的同学。
> 目标：在 **AutoDL RTX 5090（32GB）** 服务器上，完整跑通 `videopipe_task1_boost` 的准备、训练、推理、集成和提交。

---

## 0. 先读这 3 条（避免 90% 新手踩坑）

1. **所有长任务必须放在 tmux 里运行**，否则 SSH 断开训练就停。
2. **代码放系统盘，数据和输出放数据盘**（AutoDL 通常是 `/root/autodl-tmp`），避免系统盘爆满。
3. **先做 2 epoch 小跑通**，再正式长训，避免一晚上白跑。

---

## 1. 你的服务器配置解读（你的资源够不够）

你当前配置：

- 镜像：PyTorch 2.8.0 / Python 3.12 / Ubuntu 22.04
- CUDA：12.8
- GPU：RTX 5090 32GB ×1
- CPU：16 vCPU
- 内存：90GB
- 硬盘：系统盘 30GB，数据盘 50GB（可扩展）

这套配置对于本项目是 **很充足** 的，尤其 5090 的 32GB 显存能比文档里的 24GB 方案更大胆地调 batch。

---

## 2. 在本机通过 SSH 连接到 AutoDL（含 Cursor）

## 2.1 获取连接信息

在 AutoDL 控制台拿到：

- 公网 IP（或域名）
- 端口（默认可能不是 22）
- 用户名（常见 `root`）
- 密码或私钥

## 2.2 本机终端先验证 SSH

```bash
ssh root@<你的IP> -p <你的端口>
```

如果你用私钥：

```bash
ssh -i ~/.ssh/<你的私钥文件> root@<你的IP> -p <你的端口>
```

首次连接会问 `yes/no`，输入 `yes`。

## 2.3 在 Cursor 里配置 SSH

1. 打开 Cursor。
2. `Remote-SSH`（或连接远程主机）里添加主机。
3. 使用与你本机一致的 Host 配置（建议先在本机能连通再用 Cursor）。

可在本机 `~/.ssh/config` 配置（推荐）：

```sshconfig
Host autodl-videopipe
  HostName <你的IP>
  User root
  Port <你的端口>
  IdentityFile ~/.ssh/<你的私钥文件>
  ServerAliveInterval 30
  ServerAliveCountMax 120
```

之后连接就可用：

```bash
ssh autodl-videopipe
```

---

## 3. tmux 保命指南（必须掌握）

## 3.1 安装 tmux（若未安装）

```bash
apt update && apt install -y tmux
```

## 3.2 最常用命令

```bash
# 创建会话
tmux new -s vp

# 查看会话
tmux ls

# 重新进入会话
tmux attach -t vp

# 从会话“暂时离开”（不停止任务）
# 按键：Ctrl+b 然后按 d

# 结束会话（会杀死该会话里的进程）
tmux kill-session -t vp
```

## 3.3 推荐 3 个窗口分工

进入 `tmux new -s vp` 后：

- 窗口1：跑训练命令
- 窗口2：`watch -n 2 nvidia-smi` 看显卡
- 窗口3：`tail -f train.log` 看日志

创建新窗口：`Ctrl+b` 然后 `c`。
窗口切换：`Ctrl+b` 然后 `0/1/2...`。

---

## 4. 服务器开机后的“环境体检”

连接到服务器后先执行：

```bash
nvidia-smi
nvcc --version
python --version
pip --version
nproc
free -h
df -h
```

你要重点确认：

- `nvidia-smi` 识别到 RTX 5090（32GB）
- CUDA 版本与 PyTorch 可兼容
- 数据盘剩余空间够（建议 >100GB 更安心）

再检查 PyTorch：

```bash
python - <<'PY'
import torch
print('torch:', torch.__version__)
print('cuda available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('gpu:', torch.cuda.get_device_name(0))
    p=torch.cuda.get_device_properties(0)
    print('vram(GB):', round(p.total_memory/1024**3,2))
    print('cuda runtime:', torch.version.cuda)
PY
```

---

## 5. 项目目录规划（专为 AutoDL 设计）

> 原则：**代码在系统盘，数据和输出在数据盘**。
> AutoDL 常用数据盘路径：`/root/autodl-tmp`

建议统一为：

```text
/root/autodl-tmp/videopipe_task1/
  code/videopipe_task1_boost/
  data/
    qvpipe_raw/
    qvpipe_meta/
    qvpipe_cache/superimg/
    sewer_ml/                # 可选
    sewer_ml_meta/           # 可选
  outputs/
```

创建命令：

```bash
mkdir -p /root/autodl-tmp/videopipe_task1/code
mkdir -p /root/autodl-tmp/videopipe_task1/data/qvpipe_raw
mkdir -p /root/autodl-tmp/videopipe_task1/data/qvpipe_meta
mkdir -p /root/autodl-tmp/videopipe_task1/data/qvpipe_cache/superimg
mkdir -p /root/autodl-tmp/videopipe_task1/data/sewer_ml
mkdir -p /root/autodl-tmp/videopipe_task1/data/sewer_ml_meta
mkdir -p /root/autodl-tmp/videopipe_task1/outputs
```

---

## 6. 把本机项目代码传到服务器（3 种方式）

## 6.1 推荐：git clone（如果你已有仓库）

```bash
cd /root/autodl-tmp/videopipe_task1/code
git clone <你的仓库地址> videopipe_task1_boost
```

## 6.2 用 scp 上传本地目录

在**本机终端**执行：

```bash
scp -P <端口> -r /本机路径/videopipe_task1_boost root@<IP>:/root/autodl-tmp/videopipe_task1/code/
```

## 6.3 用 rsync（断点续传更稳）

在**本机终端**执行：

```bash
rsync -avP -e "ssh -p <端口>" /本机路径/videopipe_task1_boost/ root@<IP>:/root/autodl-tmp/videopipe_task1/code/videopipe_task1_boost/
```

上传后检查：

```bash
cd /root/autodl-tmp/videopipe_task1/code/videopipe_task1_boost
ls
```

---

## 7. 创建 Python 环境并安装依赖

> 说明：你的镜像是 Python 3.12 + Torch 2.8.0，建议优先沿用镜像默认环境；若你更想隔离，建议 venv。

## 7.1 使用 venv（推荐）

```bash
cd /root/autodl-tmp/videopipe_task1/code/videopipe_task1_boost
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 7.2 验证核心依赖

```bash
python - <<'PY'
mods=['torch','torchvision','numpy','pandas','yaml','sklearn']
for m in mods:
    try:
        __import__(m)
        print(m, 'OK')
    except Exception as e:
        print(m, 'FAIL', e)
PY
```

`decord` 如安装失败：

```bash
pip install decord || true
```

失败也不一定阻塞（代码可回退 OpenCV，但会慢）。

---

## 8. 配置文件改路径（这一步最关键）

你需要把 `configs/*.yaml` 中的路径从示例路径（`/root/workspace/...`）改成你的 AutoDL 实际路径（`/root/autodl-tmp/...`）。

优先检查这些配置：

- `configs/prepare_manifest.yaml`
- `configs/split_folds.yaml`
- `configs/cache_superimages.yaml`
- `configs/train_regnet_main.yaml`
- `configs/train_videoswin_aux.yaml`
- `configs/infer_regnet_main.yaml`
- `configs/infer_videoswin_aux.yaml`
- `configs/ensemble.yaml`
- `configs/submit.yaml`

建议你统一：

- 数据根目录：`/root/autodl-tmp/videopipe_task1/data`
- 输出根目录：`/root/autodl-tmp/videopipe_task1/outputs`

---

## 9. 下载/放置数据集（注意数据盘位置）

把比赛数据放在：

```text
/root/autodl-tmp/videopipe_task1/data/qvpipe_raw/*.mp4
/root/autodl-tmp/videopipe_task1/data/qvpipe_meta/qvpipe_train.json
/root/autodl-tmp/videopipe_task1/data/qvpipe_meta/qvpipe_test.json
/root/autodl-tmp/videopipe_task1/data/qvpipe_meta/sample_submission.csv
```

数据检查命令：

```bash
ls /root/autodl-tmp/videopipe_task1/data/qvpipe_raw | head
ls /root/autodl-tmp/videopipe_task1/data/qvpipe_raw | wc -l
head -n 2 /root/autodl-tmp/videopipe_task1/data/qvpipe_meta/sample_submission.csv
python - <<'PY'
import json
p='/root/autodl-tmp/videopipe_task1/data/qvpipe_meta/qvpipe_train.json'
with open(p,'r',encoding='utf-8') as f:
    d=json.load(f)
print('train entries:', len(d) if isinstance(d,list) else len(d.get('database',{})))
PY
```

---

## 10. 面向 RTX 5090 的推荐训练参数（单卡最优起步）

基于项目文档与 32GB 显存，建议分阶段调优：

## 10.1 第一阶段（稳妥跑通）

- RegNet 主模型：`batch_size=4`，`grad_accum_steps=1`
- VideoSwin：`batch_size=2`，`grad_accum_steps=1`
- `amp: true`
- `num_workers: 8`（若卡住降到 4）

## 10.2 第二阶段（5090 提速）

若 `nvidia-smi` 显存 < 20GB，可尝试：

- RegNet：`batch_size=8`
- VideoSwin：`batch_size=4`

命令行覆盖示例：

```bash
python -m src.scripts.train --config configs/train_regnet_main.yaml \
  --set data.loader.batch_size=8 train.grad_accum_steps=1

python -m src.scripts.train --config configs/train_videoswin_aux.yaml \
  --set data.loader.batch_size=4 train.grad_accum_steps=1
```

如果爆显存（OOM）：

- 先把 batch 减半
- 再把 `num_workers` 从 8 降到 4

---

## 11. 比赛官网与提交网站状态检查（可访问性）

本项目对应链接：

- 比赛介绍页（VideoPipe Challenge @ ICPR2022）：`https://sites.google.com/view/videopipechallenge`
- 提交页（CodaLab）：`https://codalab.lisn.upsaclay.fr/competitions/2232#learn_the_details`

你可以在服务器上做连通性自检：

```bash
curl -I -L https://sites.google.com/view/videopipechallenge
curl -I -L https://codalab.lisn.upsaclay.fr/competitions/2232#learn_the_details
```

说明：

- 返回 `200`/`302` 一般表示网站在线。
- 若返回 `403/连接失败`，通常是机房网络策略限制，不代表比赛页面失效。
- **能否提交并拿到分数** 的最终确认方式：登录 CodaLab 账号后手动上传一个合法 `submission.zip` 做实测。

---

## 12. 正式训练的完整顺序（严格模式，不用外部数据）

以下都在 tmux 的训练窗口执行：

```bash
source /root/autodl-tmp/videopipe_task1/code/videopipe_task1_boost/.venv/bin/activate
cd /root/autodl-tmp/videopipe_task1/code/videopipe_task1_boost
```

## 12.1 先跑 2 epoch 冒烟测试（强烈建议）

```bash
python -m src.scripts.train --config configs/train_regnet_main.yaml \
  --set train.epochs=2 scheduler.epochs=2 \
  experiment.output_dir=/root/autodl-tmp/videopipe_task1/outputs/test_run \
  experiment.name=test_run
```

成功标准：

- 能跑完 2 epoch
- 生成 `best.ckpt` 和 `last.ckpt`
- 没有 NaN/OOM

## 12.2 数据准备

```bash
python -m src.scripts.prepare_manifest --config configs/prepare_manifest.yaml
python -m src.scripts.split_folds --config configs/split_folds.yaml
python -m src.scripts.cache_superimages --config configs/cache_superimages.yaml
```

## 12.3 训练主模型与辅模型（串行）

```bash
python -m src.scripts.train --config configs/train_regnet_main.yaml
python -m src.scripts.train --config configs/train_videoswin_aux.yaml
```

## 12.4 验证集推理 + 搜索集成权重

```bash
python -m src.scripts.infer --config configs/infer_regnet_main.yaml \
  --set inference.split=val inference.pred_name=pred_regnet_main_val.csv

python -m src.scripts.infer --config configs/infer_videoswin_aux.yaml \
  --set inference.split=val inference.pred_name=pred_videoswin_aux_val.csv

python -m src.scripts.search_ensemble_weights --config configs/search_ensemble_weights.yaml
```

## 12.5 测试集推理 + 集成 + 打包提交

```bash
python -m src.scripts.infer --config configs/infer_regnet_main.yaml
python -m src.scripts.infer --config configs/infer_videoswin_aux.yaml
python -m src.scripts.ensemble --config configs/ensemble.yaml
python -m src.scripts.submit --config configs/submit.yaml
```

---

## 13. 训练中如何监控、判断是否正常、判断是否结束

## 13.1 实时监控

GPU 监控（tmux 窗口2）：

```bash
watch -n 2 nvidia-smi
```

日志监控（tmux 窗口3）：

```bash
tail -f /root/autodl-tmp/videopipe_task1/outputs/regnet_main_superimg_mil_asl/train.log
```

## 13.2 训练正常的信号

- `train_loss` 随 epoch 整体下降
- `val_mAP` 不是一直 0，并逐步上升
- GPU 利用率大部分时间在 70% 以上
- 每个 epoch 都有稳定速度，不突然卡死

## 13.3 训练结束的信号

- 控制台返回 shell 提示符（命令执行完）
- 输出目录里存在：
  - `best.ckpt`
  - `last.ckpt`
  - `history.json`
  - `train.log`

快速检查：

```bash
ls -lh /root/autodl-tmp/videopipe_task1/outputs/regnet_main_superimg_mil_asl/
python - <<'PY'
import json
p='/root/autodl-tmp/videopipe_task1/outputs/regnet_main_superimg_mil_asl/history.json'
h=json.load(open(p))
print('epochs_done:', len(h))
print('best_val_mAP:', max(x['val_mAP'] for x in h))
PY
```

---

## 14. 断线、报错、重启后的恢复

## 14.1 SSH 断了怎么办

重连后：

```bash
ssh autodl-videopipe
# 或 ssh root@IP -p 端口

tmux attach -t vp
```

## 14.2 训练中断后续跑

```bash
python -m src.scripts.train --config configs/train_regnet_main.yaml \
  --set resume.path=/root/autodl-tmp/videopipe_task1/outputs/regnet_main_superimg_mil_asl/last.ckpt
```

## 14.3 常见错误速查

- `CUDA out of memory`：减小 `batch_size`
- DataLoader 卡住：`num_workers` 降到 4 或 2
- 找不到视频：检查 yaml 路径是否都改为 `/root/autodl-tmp/...`
- `decord` 导入失败：安装 decord 或接受 OpenCV 慢速回退

---

## 15. 每次开工的“一键顺序”（你可以直接照抄）

```bash
ssh autodl-videopipe

tmux new -s vp

cd /root/autodl-tmp/videopipe_task1/code/videopipe_task1_boost
source .venv/bin/activate

# 监控窗口（新开 tmux 窗口）
# watch -n 2 nvidia-smi

# 正式训练（示例）
python -m src.scripts.train --config configs/train_regnet_main.yaml 2>&1 | tee train_regnet.log
```

---

## 16. 最后提醒（非常重要）

1. 首次正式训练前，先确认所有配置路径都指向 `/root/autodl-tmp/videopipe_task1/...`。
2. 单卡下请串行训练 RegNet 和 VideoSwin，不要并行抢显存。
3. 提交前一定做 `sample_submission` 的列名和行数一致性检查。
4. 比赛网站是否“还能评测”，以你登录 CodaLab 后上传小样本的实测结果为准。

祝你首跑顺利、尽快出第一个可提交分数。
