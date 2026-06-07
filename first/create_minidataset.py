import os
import shutil
import random
from tqdm import tqdm

SOURCE_DIR = "data/train_audio"
TARGET_DIR = "data/mini_audio"

NUM_CLASSES = 100
FILES_PER_CLASS = 30
MIN_FILES = 30

random.seed(42)

if os.path.exists(TARGET_DIR):

    print("删除旧 mini_audio...")

    shutil.rmtree(TARGET_DIR)

os.makedirs(TARGET_DIR, exist_ok=True)


labels = [
    d for d in os.listdir(SOURCE_DIR)
    if os.path.isdir(os.path.join(SOURCE_DIR, d))
]

selected_labels = []

# 过滤小类别
for label in labels:

    label_path = os.path.join(SOURCE_DIR, label)

    files = [
        f for f in os.listdir(label_path)
        if f.endswith(".ogg")
    ]

    if len(files) >= MIN_FILES:

        selected_labels.append(label)

print("满足条件类别数:", len(selected_labels))

# 随机选择类别
selected_labels = random.sample(
    selected_labels,
    min(NUM_CLASSES, len(selected_labels))
)


for label in tqdm(selected_labels):

    src_label_path = os.path.join(SOURCE_DIR, label)
    dst_label_path = os.path.join(TARGET_DIR, label)

    os.makedirs(dst_label_path, exist_ok=True)

    files = [
        f for f in os.listdir(src_label_path)
        if f.endswith(".ogg")
    ]

    selected_files = random.sample(
        files,
        FILES_PER_CLASS
    )

    for file_name in selected_files:

        src_file = os.path.join(src_label_path, file_name)
        dst_file = os.path.join(dst_label_path, file_name)

        shutil.copy(src_file, dst_file)

print("Mini dataset 创建完成")