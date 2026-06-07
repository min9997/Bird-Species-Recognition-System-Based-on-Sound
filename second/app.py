import gradio as gr
import torch
import torch.nn as nn
import torchvision.models as models
import librosa
import numpy as np
import pandas as pd

SR = 16000
TARGET_LEN = 313
N_MELS = 64

label_map = np.load(
    "features/label_map.npy",
    allow_pickle=True
).item()

idx_to_label = {
    v:k for k,v in label_map.items()
}

taxonomy = pd.read_csv("../data/taxonomy.csv")

name_map = {}

for _, row in taxonomy.iterrows():

    primary = row["primary_label"]
    scientific = row["scientific_name"]

    name_map[primary] = scientific

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

num_classes = len(label_map)

model = models.efficientnet_b0(weights=None)

model.features[0][0] = nn.Conv2d(
    1,
    32,
    kernel_size=3,
    stride=2,
    padding=1,
    bias=False
)

model.classifier[1] = nn.Linear(
    model.classifier[1].in_features,
    num_classes
)

model.load_state_dict(
    torch.load(
        "best_modelv2.pth",
        map_location=device
    )
)

model = model.to(device)
model.eval()

def extract_mel(audio_path):

    audio, sr = librosa.load(
        audio_path,
        sr=SR
    )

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

    mel = (
        mel - mel.mean()
    ) / (
        mel.std() + 1e-6
    )

    if mel.shape[1] < TARGET_LEN:

        mel = np.pad(
            mel,
            (
                (0,0),
                (0, TARGET_LEN - mel.shape[1])
            )
        )

    else:

        mel = mel[:, :TARGET_LEN]

    return mel
def predict(audio_path):

    audio, sr = librosa.load(
        audio_path,
        sr=SR
    )

    WINDOW = SR * 5

    results = []

    for start in range(
        0,
        len(audio) - WINDOW + 1,
        WINDOW
    ):

        clip = audio[
            start:start + WINDOW
        ]

        mel = librosa.feature.melspectrogram(
            y=clip,
            sr=sr,
            n_fft=1024,
            hop_length=320,
            n_mels=N_MELS
        )

        mel = librosa.power_to_db(mel)

        mel = (
            mel - mel.mean()
        ) / (
            mel.std() + 1e-6
        )

        if mel.shape[1] < TARGET_LEN:

            mel = np.pad(
                mel,
                (
                    (0,0),
                    (0, TARGET_LEN - mel.shape[1])
                )
            )

        else:

            mel = mel[:, :TARGET_LEN]

        x = torch.tensor(
            mel,
            dtype=torch.float32
        ).unsqueeze(0).unsqueeze(0)

        x = x.to(device)

        with torch.no_grad():

            prob = torch.sigmoid(
                model(x)
            )[0].cpu().numpy()

        topk = np.argsort(prob)[::-1][:3]

        sec = start // SR

        results.append(
            f"\n{sec}s - {sec+5}s\n"
        )

        for idx in topk:

            label = idx_to_label[idx]

            score = prob[idx]

            sci_name = name_map.get(
                label,
                "Unknown"
            )

            results.append(
                f"{label}"
                f" ({sci_name})"
                f" : {score:.4f}\n"
            )

    return "".join(results)


demo = gr.Interface(
    fn=predict,
    inputs=gr.Audio(type="filepath"),
    outputs="text",
    title="Bird Sound Recognition",
    description="Upload bird audio for prediction"
)

demo.launch()
