import os
import numpy as np
import pandas as pd
import librosa
import torch
import torch.nn as nn
import torchvision.models as models
from sklearn.metrics import average_precision_score
from tqdm import tqdm

label_map = np.load("features/label_map.npy", allow_pickle=True).item()

from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import roc_auc_score
def evaluate(model, device):

    model.eval()

    X = np.load("features/soundscape_X.npy")
    Y = np.load("features/soundscape_Y.npy")

    X = torch.tensor(X, dtype=torch.float32).unsqueeze(1)
    Y = torch.tensor(Y, dtype=torch.float32)

    dataset = TensorDataset(X, Y)

    loader = DataLoader(
        dataset,
        batch_size=64,
        shuffle=False
    )

    preds = []
    trues = []

    with torch.no_grad():

        for x, y in loader:

            x = x.to(device)

            prob = torch.sigmoid(
                model(x)
            ).cpu().numpy()

            preds.append(prob)
            trues.append(y.numpy())

    preds = np.vstack(preds)
    trues = np.vstack(trues)

    aps = []
    aucs = []

    for i in range(trues.shape[1]):

        positives = np.sum(trues[:, i])

        # mAP
        if positives > 0:
            aps.append(
                average_precision_score(
                    trues[:, i],
                    preds[:, i]
                )
            )

        # ROC-AUC
        if (
                positives > 0 and
                positives < len(trues[:, i])
        ):
            aucs.append(
                roc_auc_score(
                    trues[:, i],
                    preds[:, i]
                )
            )

    return np.mean(aps), np.mean(aucs)
