import os
import numpy as np
import pandas as pd
import librosa
import torch
from tqdm import tqdm
from multiprocessing import Pool, cpu_count

SR = 16000
TARGET_LEN = 313
N_MELS = 64

CSV_PATH = "../data/train.csv"
AUDIO_DIR = "../data/train_audio"

df = pd.read_csv(CSV_PATH)

labels = set()
for x in df["primary_label"]:
    labels.update(str(x).split(";"))

label_map = {l: i for i, l in enumerate(sorted(labels))}
num_classes = len(label_map)

def extract(row):

    try:
        path = os.path.join(AUDIO_DIR, row["filename"])

        audio, sr = librosa.load(path, sr=SR, mono=True)

        # audio = librosa.util.fix_length(audio, size=SR * 5)
        if len(audio) > SR * 5:
            start = np.random.randint(
                0,
                len(audio) - SR * 5
            )

            audio = audio[start:start + SR * 5]

        else:
            audio = librosa.util.fix_length(
                audio,
                size=SR * 5
            )

        mel = librosa.feature.melspectrogram(
            y=audio,
            sr=sr,
            n_fft=1024,
            hop_length=320,
            n_mels=N_MELS
        )

        mel = librosa.power_to_db(mel)

        freq_mask = np.random.randint(0, 8)

        if freq_mask > 0:
            f0 = np.random.randint(
                0,
                mel.shape[0] - freq_mask
            )

            mel[f0:f0 + freq_mask, :] = 0

        # time mask
        time_mask = np.random.randint(0, 20)

        if time_mask > 0:
            t0 = np.random.randint(
                0,
                mel.shape[1] - time_mask
            )

            mel[:, t0:t0 + time_mask] = 0

        # normalize
        mel = (mel - mel.mean()) / (mel.std() + 1e-6)

        # pad / cut
        if mel.shape[1] < TARGET_LEN:
            pad = TARGET_LEN - mel.shape[1]
            mel = np.pad(mel, ((0, 0), (0, pad)))
        else:
            mel = mel[:, :TARGET_LEN]

        # label
        y = np.zeros(num_classes, dtype=np.float32)

        for l in str(row["primary_label"]).split(";"):
            # if l in label_map:
            #     y[label_map[l]] = 1
            labels = []

            # primary
            labels += str(row["primary_label"]).split(";")

            # secondary
            sec = str(row["secondary_labels"])

            sec = sec.replace("[", "")
            sec = sec.replace("]", "")
            sec = sec.replace("'", "")
            sec = sec.replace('"', "")

            labels += sec.split(",")

            for l in labels:

                l = l.strip()

                if l in label_map:
                    y[label_map[l]] = 1

        return mel.astype(np.float32), y

    except:
        return None

if __name__ == "__main__":

    rows = [row for _, row in df.iterrows()]

    X, Y = [], []

    workers = max(1, cpu_count() - 1)

    print("使用CPU核心数:", workers)

    with Pool(workers) as pool:

        for res in tqdm(pool.imap_unordered(extract, rows), total=len(rows)):

            if res is not None:
                x, y = res
                X.append(x)
                Y.append(y)

    X = np.array(X, dtype=np.float32)
    Y = np.array(Y, dtype=np.float32)

    print("最终数据:", X.shape, Y.shape)

    os.makedirs("features", exist_ok=True)

    np.save("features/X.npy", X)
    np.save("features/Y.npy", Y)
    np.save("features/label_map.npy", label_map)

    print("dataset生成完成")