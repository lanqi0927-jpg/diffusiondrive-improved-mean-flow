#!/bin/bash
set -e  # 遇到错误立即停止

# ==========================================
# 1. 下载 Metadata (单个文件，wget -c 自动处理续传)
# ==========================================
echo "Downloading Metadata..."
# 如果标记文件存在，跳过
if [ ! -f "metadata.done" ]; then
    wget -c --no-check-certificate https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/main/openscene-v1.1/openscene_metadata_test.tgz
    
    echo "Extracting metadata..."
    tar -xzf openscene_metadata_test.tgz
    rm -f openscene_metadata_test.tgz
    touch metadata.done  # 打个勾，表示完成了
else
    echo "Metadata already processed. Skipping."
fi

# ==========================================
# 2. 下载 Camera 数据 (0-31)
# ==========================================
for split in {0..31}; do
    MARKER="camera_split_${split}.done"
    
    # 检查是否已经做完了
    if [ -f "$MARKER" ]; then
        echo "Camera Split ${split} already done. Skipping."
        continue
    fi

    echo "Processing Camera Split ${split}..."
    # -c 断点续传：如果上次下了一半，会接着下
    wget -c --no-check-certificate https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/main/openscene-v1.1/openscene_sensor_test_camera/openscene_sensor_test_camera_${split}.tgz
    
    tar -xzf openscene_sensor_test_camera_${split}.tgz
    rm -f openscene_sensor_test_camera_${split}.tgz
    
    # 完成后创建一个空文件作为标记
    touch "$MARKER"
done

# ==========================================
# 3. 下载 LiDAR 数据 (0-31)
# ==========================================
for split in {0..31}; do
    MARKER="lidar_split_${split}.done"
    
    if [ -f "$MARKER" ]; then
        echo "LiDAR Split ${split} already done. Skipping."
        continue
    fi

    echo "Processing LiDAR Split ${split}..."
    wget -c --no-check-certificate https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/main/openscene-v1.1/openscene_sensor_test_lidar/openscene_sensor_test_lidar_${split}.tgz
    
    tar -xzf openscene_sensor_test_lidar_${split}.tgz
    rm -f openscene_sensor_test_lidar_${split}.tgz
    
    touch "$MARKER"
done

# ==========================================
# 4. 整理临时文件夹
# ==========================================
echo "Organizing files..."

# 移动 MetaData
if [ -d "openscene-v1.1/meta_datas" ]; then
    # 如果目标目录不存在，创建它
    mkdir -p test_navsim_logs
    # 使用 rsync 合并（比 mv 更安全，防止文件夹已存在报错）
    rsync -a openscene-v1.1/meta_datas/ test_navsim_logs/
    rm -rf openscene-v1.1/meta_datas
fi

# 移动 Sensor Blobs
if [ -d "openscene-v1.1/sensor_blobs" ]; then
    mkdir -p test_sensor_blobs
    rsync -a openscene-v1.1/sensor_blobs/ test_sensor_blobs/
    rm -rf openscene-v1.1/sensor_blobs
fi

# 清理空目录
rm -rf openscene-v1.1

echo "Download Finished!"