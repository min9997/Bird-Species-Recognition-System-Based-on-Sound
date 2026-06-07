import os
import numpy as np
import pandas as pd
import librosa
from tqdm import tqdm
from multiprocessing import Pool, cpu_count

SR = 16000
WINDOW = 5 * SR
TARGET_LEN = 313
N_MELS = 64

AUDIO_DIR = "../data/train_soundscapes"
CSV_PATH = "../data/train_soundscapes_labels.csv"

df = pd.read_csv(CSV_PATH)
label_map = np.load("features/label_map.npy", allow_pickle=True).item()


def time_to_sec(t):
    h, m, s = t.split(":")
    return int(h) * 3600 + int(m) * 60 + int(s)


df["start_sec"] = df["start"].apply(time_to_sec)


def process_file(fname):
    path = os.path.join(AUDIO_DIR, fname)
    try:
        audio, _ = librosa.load(path, sr=SR)
    except:
        return [], []

    results_x = []
    results_y = []
    results_meta = []  # 用于调试

    for start in range(0, len(audio) - WINDOW + 1, WINDOW):  # 非重叠
        clip = audio[start:start + WINDOW]

        # 提取 mel（和训练保持一致）
        mel = librosa.feature.melspectrogram(
            y=clip, sr=SR, n_fft=1024, hop_length=320, n_mels=N_MELS
        )
        mel = librosa.power_to_db(mel)
        mel = (mel - mel.mean()) / (mel.std() + 1e-6)

        if mel.shape[1] < TARGET_LEN:
            mel = np.pad(mel, ((0, 0), (0, TARGET_LEN - mel.shape[1])))
        else:
            mel = mel[:, :TARGET_LEN]

        # 标签
        sec = start // SR
        window_df = df[(df["filename"] == fname) & (df["start_sec"] == sec)]

        y = np.zeros(len(label_map), dtype=np.float32)
        has_label = False
        for _, row in window_df.iterrows():
            for l in str(row["primary_label"]).split(";"):
                l = l.strip()
                if l in label_map:
                    y[label_map[l]] = 1
                    has_label = True

        results_x.append(mel.astype(np.float32))
        results_y.append(y)
        if has_label:
            results_meta.append((fname, sec, y.sum()))

    return results_x, results_y, results_meta


if __name__ == "__main__":
    files = df["filename"].unique()
    print("处理文件数:", len(files))

    X, Y = [], []
    meta = []

    with Pool(max(1, cpu_count() - 2)) as pool:
        for res_x, res_y, res_meta in tqdm(pool.imap(process_file, files), total=len(files)):
            X.extend(res_x)
            Y.extend(res_y)
            meta.extend(res_meta)

    X = np.array(X, dtype=np.float32)
    Y = np.array(Y, dtype=np.float32)

    print("Soundscape 评估集:", X.shape, Y.shape)
    print("正样本 window 比例:", Y.sum(axis=1).mean())
    print("有标签的 window 数量:", len([m for m in meta if m[2] > 0]))

    os.makedirs("features", exist_ok=True)
    np.save("features/soundscape_X.npy", X)
    np.save("features/soundscape_Y.npy", Y)

