import os
import glob

# === 配置区域 ===
# 原始配置文件里写死的路径 (不用动)
OLD_DATA_PATH = "/root/workspace/videopipe_task1/data"
OLD_OUTPUT_PATH = "/root/workspace/videopipe_task1/outputs"

# 您现在的实际路径 (位于数据盘的 videopipe_task1 目录下)
NEW_DATA_PATH = "/root/autodl-tmp/videopipe_task1/data"
NEW_OUTPUT_PATH = "/root/autodl-tmp/videopipe_task1/outputs"
# =================

# 找到 configs 文件夹下所有的 yaml 文件
config_files = glob.glob("configs/*.yaml")
print(f"🔍 找到 {len(config_files)} 个配置文件，开始修正路径...")

count = 0
for cf in config_files:
    with open(cf, 'r', encoding='utf-8') as f:
        content = f.read()
    
    new_content = content
    modified = False
    
    # 替换数据路径
    if OLD_DATA_PATH in new_content:
        new_content = new_content.replace(OLD_DATA_PATH, NEW_DATA_PATH)
        modified = True
        
    # 替换输出路径
    if OLD_OUTPUT_PATH in new_content:
        new_content = new_content.replace(OLD_OUTPUT_PATH, NEW_OUTPUT_PATH)
        modified = True
            
    if modified:
        with open(cf, 'w', encoding='utf-8') as f:
            f.write(new_content)
        print(f"✅ 已修正: {cf}")
        count += 1

print(f"\n🎉 完成！共修改了 {count} 个文件。")
print(f"配置文件现在指向数据目录：{NEW_DATA_PATH}")