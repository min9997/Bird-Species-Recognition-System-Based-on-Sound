import os
import librosa
import numpy as np

from multiprocessing import Pool, cpu_count
from tqdm import tqdm

DATASET_PATH = "data/processed_audio"

SR = 16000

tasks = []

for label in os.listdir(DATASET_PATH):

    label_path = os.path.join(DATASET_PATH, label)

    if not os.path.isdir(label_path):
        continue

    for file_name in os.listdir(label_path):

        if file_name.endswith(".ogg"):

            file_path = os.path.join(
                label_path,
                file_name
            )

            tasks.append((file_path, label))



def extract_feature(task):

    file_path, label = task

    try:

        signal, sr = librosa.load(
            file_path,
            sr=SR
        )

        mfcc = librosa.feature.mfcc(
            y=signal,
            sr=sr,
            n_mfcc=13
        )

        mfcc_mean = np.mean(mfcc, axis=1)
        mfcc_std = np.std(mfcc, axis=1)

        pitch = librosa.yin(
            signal,
            fmin=50,
            fmax=2000
        )

        pitch_mean = np.mean(pitch)
        pitch_std = np.std(pitch)


        rms = librosa.feature.rms(y=signal)

        rms_mean = np.mean(rms)
        rms_std = np.std(rms)


        spectral_centroid = librosa.feature.spectral_centroid(
            y=signal,
            sr=sr
        )

        centroid_mean = np.mean(spectral_centroid)
        centroid_std = np.std(spectral_centroid)

        zcr = librosa.feature.zero_crossing_rate(
            signal
        )

        zcr_mean = np.mean(zcr)
        zcr_std = np.std(zcr)


        feature_vector = np.hstack([

            mfcc_mean,
            mfcc_std,

            pitch_mean,
            pitch_std,

            rms_mean,
            rms_std,

            centroid_mean,
            centroid_std,

            zcr_mean,
            zcr_std
        ])

        return feature_vector, label

    except Exception as e:

        print("错误文件:", file_path)
        print(e)

        return None

if __name__ == "__main__":

    num_workers = cpu_count()

    print("CPU核心数:", num_workers)

    with Pool(num_workers) as pool:

        results = list(tqdm(
            pool.imap(extract_feature, tasks),
            total=len(tasks)
        ))

    results = [
        r for r in results
        if r is not None
    ]

    X = [r[0] for r in results]
    y = [r[1] for r in results]

    X = np.array(X)
    y = np.array(y)

    print("X shape:", X.shape)
    print("y shape:", y.shape)

    # 保存
    os.makedirs("features", exist_ok=True)

    np.save("features/X.npy", X)
    np.save("features/y.npy", y)

    print("特征提取完成")