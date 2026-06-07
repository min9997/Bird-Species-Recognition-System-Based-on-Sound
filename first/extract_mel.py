import os
import librosa
import numpy as np

from multiprocessing import Pool, cpu_count
from tqdm import tqdm

DATASET_PATH = "data/processed_audio"

SR = 16000
N_MELS = 64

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


TARGET_LENGTH = 313

def audio_to_mel(signal, sr):

    mel = librosa.feature.melspectrogram(
        y=signal,
        sr=sr,
        n_mels=N_MELS
    )

    mel_db = librosa.power_to_db(
        mel,
        ref=np.max
    )

    # 标准化
    mel_db = (
        mel_db - mel_db.mean()
    ) / (mel_db.std() + 1e-8)


    if mel_db.shape[1] < TARGET_LENGTH:

        pad_width = TARGET_LENGTH - mel_db.shape[1]

        mel_db = np.pad(
            mel_db,
            pad_width=((0, 0), (0, pad_width)),
            mode='constant'
        )

    else:

        mel_db = mel_db[:, :TARGET_LENGTH]

    return mel_db

def add_noise(signal):

    noise = 0.005 * np.random.randn(len(signal))

    return signal + noise

def pitch_shift(signal, sr):

    return librosa.effects.pitch_shift(
        signal,
        sr=sr,
        n_steps=2
    )

def time_stretch(signal):

    return librosa.effects.time_stretch(
        signal,
        rate=1.1
    )

def extract_feature(task):

    file_path, label = task

    try:

        signal, sr = librosa.load(
            file_path,
            sr=SR
        )

        features = []

        mel = audio_to_mel(signal, sr)

        features.append((mel, label))

        noisy_signal = add_noise(signal)

        mel_noise = audio_to_mel(
            noisy_signal,
            sr
        )

        features.append((mel_noise, label))

        pitch_signal = pitch_shift(
            signal,
            sr
        )

        mel_pitch = audio_to_mel(
            pitch_signal,
            sr
        )

        features.append((mel_pitch, label))

        stretch_signal = time_stretch(
            signal
        )

        mel_stretch = audio_to_mel(
            stretch_signal,
            sr
        )

        features.append((mel_stretch, label))

        return features

    except Exception as e:

        print("错误:", file_path)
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

    X = []
    y = []

    # 展开增强结果
    for result in results:

        if result is None:
            continue

        for mel, label in result:

            X.append(mel)
            y.append(label)

    X = np.array(X)
    y = np.array(y)

    print("X shape:", X.shape)
    print("y shape:", y.shape)

    # 保存
    os.makedirs("features", exist_ok=True)

    np.save("features/X_mel.npy", X)
    np.save("features/y_mel.npy", y)

    print("增强后的Mel特征提取完成")