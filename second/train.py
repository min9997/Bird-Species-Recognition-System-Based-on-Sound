import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import torchvision.models as models
from eval_soundscape import evaluate
from torchvision.ops import sigmoid_focal_loss
X = np.load("features/X.npy")
Y = np.load("features/Y.npy")

print("数据量:", X.shape)

X = torch.tensor(X, dtype=torch.float32)
Y = torch.tensor(Y, dtype=torch.float32)

# CNN input format: (N, 1, 64, 313)
X = X.unsqueeze(1)

dataset = TensorDataset(X, Y)

train_loader = DataLoader(
    dataset,
    batch_size=32,
    shuffle=True
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

num_classes = Y.shape[1]

# model = models.efficientnet_b0(weights=None)
model = models.efficientnet_b0(
    weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1
)
# 改成单通道输入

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

model = model.to(device)

pos_weight = (Y.shape[0] - Y.sum(0)) / (Y.sum(0) + 1e-6)

pos_weight = torch.tensor(
    pos_weight,
    dtype=torch.float32
).to(device)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=3e-4,
    weight_decay=1e-4
)
EPOCHS = 25
best_map = 0
for epoch in range(EPOCHS):

    model.train()
    total_loss = 0

    for x, y in train_loader:

        x = x.to(device)
        y = y.to(device)

        optimizer.zero_grad()

        out = model(x)
        # loss = criterion(out, y)
        loss = sigmoid_focal_loss(
            out,
            y,
            reduction="mean"
        )
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    val_map, val_auc = evaluate(model, device)

    if val_map > best_map:

        best_map = val_map

        torch.save(
            model.state_dict(),
            "best_modelv2.pth"
        )

        print("保存最佳模型")

    print(f"Epoch [{epoch+1}/{EPOCHS}] Loss: {total_loss / len(train_loader):.4f}, val_map:{val_map:.4f} ROC-AUC: {val_auc:.4f}")

print("训练完成，模型已保存")
