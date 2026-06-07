import os
import librosa
import soundfile as sf
import numpy as np

from multiprocessing import Pool, cpu_count
from tqdm import tqdm

RAW_DATASET = "data/mini_audio"
PROCESSED_DATASET = "data/processed_audio"

SR = 32000
DURATION = 5

SAMPLES_PER_FILE = SR * DURATION

os.makedirs(PROCESSED_DATASET, exist_ok=True)

tasks = []

# 收集任务
for label in os.listdir(RAW_DATASET):

    label_path = os.path.join(RAW_DATASET, label)

    if not os.path.isdir(label_path):
        continue

    output_label_path = os.path.join(
        PROCESSED_DATASET,
        label
    )

    os.makedirs(output_label_path, exist_ok=True)

    for file_name in os.listdir(label_path):

        if file_name.endswith(".ogg"):

            input_path = os.path.join(
                label_path,
                file_name
            )

            output_path = os.path.join(
                output_label_path,
                file_name
            )

            tasks.append((input_path, output_path))


def process_audio(task):

    input_path, output_path = task

    try:

        signal, sr = librosa.load(
            input_path,
            sr=SR
        )

        # 固定长度
        if len(signal) >= SAMPLES_PER_FILE:

            signal = signal[:SAMPLES_PER_FILE]

        else:

            padding = SAMPLES_PER_FILE - len(signal)

            signal = np.pad(signal, (0, padding))

        # normalize
        signal = librosa.util.normalize(signal)

        sf.write(output_path, signal, SR)

    except Exception as e:

        print("错误:", input_path)
        print(e)


if __name__ == "__main__":

    num_workers = cpu_count()

    print("CPU核心数:", num_workers)

    with Pool(num_workers) as pool:

        list(tqdm(
            pool.imap(process_audio, tasks),
            total=len(tasks)
        ))

    print("预处理完成")