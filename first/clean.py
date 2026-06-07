import os
import shutil

folders = [
    "data/processed_audio",
]

for folder in folders:

    if os.path.exists(folder):

        shutil.rmtree(folder)

        print("已删除:", folder)

print("项目缓存清理完成")