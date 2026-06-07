import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import Dataset
from torch.utils.data import DataLoader

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

import torchvision.models as models

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

print("使用设备:", device)

X = np.load("features/X_mel.npy")
y = np.load("features/y_mel.npy")

print(X.shape)

label_encoder = LabelEncoder()

y = label_encoder.fit_transform(y)

num_classes = len(np.unique(y))

print("类别数:", num_classes)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

class BirdDataset(Dataset):

    def __init__(self, X, y):

        self.X = X
        self.y = y

    def __len__(self):

        return len(self.X)

    def __getitem__(self, idx):

        feature = self.X[idx]

        feature = np.expand_dims(
            feature,
            axis=0
        )

        feature = torch.tensor(
            feature,
            dtype=torch.float32
        )

        label = torch.tensor(
            self.y[idx],
            dtype=torch.long
        )

        return feature, label

train_dataset = BirdDataset(
    X_train,
    y_train
)

test_dataset = BirdDataset(
    X_test,
    y_test
)

train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True,
    num_workers=0,
    pin_memory=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=64,
    shuffle=False,
    num_workers=0,
    pin_memory=True
)

model = models.resnet18(weights=None)

# 改输入通道
model.conv1 = nn.Conv2d(
    1,
    64,
    kernel_size=7,
    stride=2,
    padding=3,
    bias=False
)

# 改输出类别
model.fc = nn.Linear(
    model.fc.in_features,
    num_classes
)

model = model.to(device)

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=0.0001
)

epochs = 10

for epoch in range(epochs):

    model.train()

    running_loss = 0.0

    correct = 0
    total = 0

    for inputs, labels in train_loader:

        inputs = inputs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(inputs)

        loss = criterion(
            outputs,
            labels
        )

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        _, predicted = torch.max(
            outputs,
            1
        )

        total += labels.size(0)

        correct += (
            predicted == labels
        ).sum().item()

    train_acc = correct / total

    model.eval()

    test_correct = 0
    test_total = 0

    with torch.no_grad():

        for inputs, labels in test_loader:

            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)

            _, predicted = torch.max(
                outputs,
                1
            )

            test_total += labels.size(0)

            test_correct += (
                predicted == labels
            ).sum().item()

    test_acc = test_correct / test_total

    print(
        f"Epoch [{epoch+1}/{epochs}] "
        f"Loss: {running_loss:.2f} "
        f"Train Acc: {train_acc:.4f} "
        f"Test Acc: {test_acc:.4f}"
    )

model.eval()

predictions = []
true_labels = []

with torch.no_grad():

    for inputs, labels in test_loader:

        inputs = inputs.to(device)
        labels = labels.to(device)

        outputs = model(inputs)

        _, preds = torch.max(
            outputs,
            1
        )

        predictions.extend(
            preds.cpu().numpy()
        )

        true_labels.extend(
            labels.cpu().numpy()
        )

acc = accuracy_score(
    true_labels,
    predictions
)

print("\nResNet18 Accuracy:", acc)


torch.save(
    model.state_dict(),
    "bird_resnet18.pth"
)

print("模型已保存")