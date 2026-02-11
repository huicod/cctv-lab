#!/bin/bash

# 设置错误时停止
set -e

echo "=== 开始 VideoPipe Task1 数据配置 ==="

# 1. 定义路径
SOURCE_TAR_DIR="/root/autodl-tmp/download_temp/OpenDataLab___VideoPipe/raw/track1-Video_Defect_Classification"
SOURCE_JSON="/root/autodl-tmp/download_temp/OpenDataLab___VideoPipe/raw/track1-qv_pipe_train.json"

WORK_ROOT="/root/autodl-tmp/videopipe_task1"
DATA_RAW_DIR="${WORK_ROOT}/data/qvpipe_raw"
DATA_META_DIR="${WORK_ROOT}/data/qvpipe_meta"
DATA_CACHE_DIR="${WORK_ROOT}/data/qvpipe_cache"

# 2. 创建目录
echo ">>> 创建目录结构..."
mkdir -p "${DATA_RAW_DIR}"
mkdir -p "${DATA_META_DIR}"
mkdir -p "${DATA_CACHE_DIR}"
echo "    完成: ${DATA_RAW_DIR}"
echo "    完成: ${DATA_META_DIR}"
echo "    完成: ${DATA_CACHE_DIR}"

# 3. 复制标注文件
echo ">>> 复制标注文件..."
if [ -f "${SOURCE_JSON}" ]; then
    cp "${SOURCE_JSON}" "${DATA_META_DIR}/qvpipe_train.json"
    echo "    已复制: qvpipe_train.json"
else
    echo "!!! 错误: 未找到源标注文件: ${SOURCE_JSON}"
    exit 1
fi

# 4. 解压视频数据
echo ">>> 解压视频数据 (这可能需要几分钟)..."
# 检查是否存在分割的tar包 (tar.gz00 ...)
# 注意: 通常 split 命令生成的是 .tar.gz00, .tar.gz01...
# 或者 .tar.gz.part00... 需要根据实际文件名调整
# 这里假设用户描述的 track1_raw_video.tar.gz00 是准确的

# 组合并解压
# 这里的 cat 写法适配 .tar.gz00 到 .tar.gz99
if ls "${SOURCE_TAR_DIR}"/track1_raw_video.tar.gz* 1> /dev/null 2>&1; then
    echo "    发现分割压缩包，正在合并解压..."
    cat "${SOURCE_TAR_DIR}"/track1_raw_video.tar.gz* | tar xz -C "${DATA_RAW_DIR}"
    
    # Check execution status
    if [ $? -eq 0 ]; then
        echo "    解压成功!"
    else
        echo "!!! 解压失败"
        exit 1
    fi
else
    echo "!!! 错误: 在 ${SOURCE_TAR_DIR} 未找到 track1_raw_video.tar.gz*"
    exit 1
fi

# 5. 处理解压后的目录结构
# 解压后通常会有一个 track1_raw_video 文件夹，我们需要把里面的视频移动到 qvpipe_raw 根目录，或者确认路径
# 如果解压出来是 qvpipe_raw/track1_raw_video/*.mp4，则 manifest 需要适配
# 这里的脚本假设我们将所有 mp4 移动到 qvpipe_raw 直接目录下，方便管理
# 或者保留 track1_raw_video 子目录，但需要生成 manifest 时指定 correct root.
# 为了简单起见，如果解压出了 track1_raw_video 子目录，我们将内容移动出来

if [ -d "${DATA_RAW_DIR}/track1_raw_video" ]; then
    echo ">>> 移动视频文件到根目录 ${DATA_RAW_DIR}..."
    mv "${DATA_RAW_DIR}/track1_raw_video"/*.mp4 "${DATA_RAW_DIR}/"
    rmdir "${DATA_RAW_DIR}/track1_raw_video"
    echo "    移动完成"
fi

# 6. 生成 sample_submission.csv (需要 Python 脚本支持)
echo ">>> 生成 sample_submission.csv (用于定义测试集)..."
# 切换到脚本所在目录 (code root)
CODE_ROOT="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "${CODE_ROOT}"

# 确保 PYTHONPATH 包含当前目录
export PYTHONPATH="${CODE_ROOT}:${PYTHONPATH}"

# 使用文件路径直接执行，避免模块查找问题
if python src/scripts/generate_sample_submission.py \
    --video_dir "${DATA_RAW_DIR}" \
    --train_json "${DATA_META_DIR}/qvpipe_train.json" \
    --output_csv "${DATA_META_DIR}/sample_submission.csv"; then
    echo "    sample_submission.csv 生成成功"
else
    echo "!!! 警告: sample_submission.csv 生成失败，请检查 python 脚本"
fi

echo "=== 数据配置脚本执行完毕 ==="
echo "请检查目录: ${DATA_RAW_DIR} 是否包含视频文件"
