#!/usr/bin/env python3
"""使用 PyTorch 训练带类别重采样的三层全连接分类网络。

输入：
    住宅区_基于导则真实标签.csv

训练策略：
    - 8 个设施特征，3 类公平性标签
    - 80% 训练集 / 20% 分层测试集
    - StandardScaler 仅在训练集拟合
    - WeightedRandomSampler 按训练集类别逆频率采样
    - 100 个 Epoch，CrossEntropyLoss
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler


PROJECT_DIR = Path(__file__).resolve().parent
INPUT_FILE = PROJECT_DIR / "住宅区_基于导则真实标签.csv"

RANDOM_STATE = 42
TEST_SIZE = 0.20
EPOCHS = 100
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4

FEATURE_COLUMNS = [
    "dist_medical",
    "dist_edu",
    "dist_biz",
    "dist_green",
    "count_medical",
    "count_edu",
    "count_biz",
    "count_green",
]
LABEL_COLUMN = "fairness_label"
LABEL_NAMES = {
    0: "高剥夺区",
    1: "中等公平区",
    2: "高公平区",
}


class ResidenceDataset(Dataset):
    def __init__(self, features: np.ndarray, labels: np.ndarray):
        self.features = torch.as_tensor(features, dtype=torch.float32)
        self.labels = torch.as_tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.features[index], self.labels[index]


class ThreeLayerMLP(nn.Module):
    """输入层到输出层共 3 个全连接层。"""

    def __init__(self, input_dim: int = 8, num_classes: int = 3):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(p=0.30),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(p=0.30),
            nn.Linear(64, num_classes),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def read_input() -> pd.DataFrame:
    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            return pd.read_csv(INPUT_FILE, encoding=encoding)
        except UnicodeDecodeError as error:
            last_error = error
    raise ValueError(f"无法识别输入文件编码：{INPUT_FILE}") from last_error


def make_weighted_sampler(
    labels: np.ndarray,
) -> tuple[WeightedRandomSampler, np.ndarray, np.ndarray]:
    class_counts = np.bincount(labels, minlength=3)
    if np.any(class_counts == 0):
        raise ValueError(f"训练集类别不完整：{class_counts.tolist()}")

    class_weights = 1.0 / class_counts.astype(np.float64)
    sample_weights = class_weights[labels]
    sampler = WeightedRandomSampler(
        weights=torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=len(labels),
        replacement=True,
    )
    return sampler, class_counts, class_weights


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    accumulated_loss = 0.0

    for features, labels in loader:
        features = features.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(features)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        accumulated_loss += loss.item() * len(labels)

    return accumulated_loss / len(loader.dataset)


@torch.no_grad()
def predict(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_labels = []
    all_predictions = []

    for features, labels in loader:
        features = features.to(device)
        logits = model(features)
        predictions = torch.argmax(logits, dim=1)
        all_labels.append(labels.numpy())
        all_predictions.append(predictions.cpu().numpy())

    return np.concatenate(all_labels), np.concatenate(all_predictions)


def main() -> None:
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"输入文件不存在：{INPUT_FILE}")

    set_seed(RANDOM_STATE)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = read_input()
    missing = [
        column
        for column in [*FEATURE_COLUMNS, LABEL_COLUMN]
        if column not in data.columns
    ]
    if missing:
        raise ValueError(f"输入文件缺少字段：{missing}")

    features = data[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    labels = pd.to_numeric(data[LABEL_COLUMN], errors="coerce")
    if features.isna().any().any() or labels.isna().any():
        raise ValueError("特征或标签中存在空值或非数值。")

    labels_array = labels.to_numpy(dtype=np.int64)
    x_train, x_test, y_train, y_test = train_test_split(
        features.to_numpy(dtype=np.float64),
        labels_array,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=labels_array,
    )

    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    x_test = scaler.transform(x_test)

    train_dataset = ResidenceDataset(x_train, y_train)
    test_dataset = ResidenceDataset(x_test, y_test)
    sampler, train_counts, class_weights = make_weighted_sampler(y_train)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        num_workers=0,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    model = ThreeLayerMLP(input_dim=len(FEATURE_COLUMNS), num_classes=3).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    print(f"运行设备：{device}")
    print(f"样本总数：{len(data)}")
    print(f"训练集：{len(x_train)}，测试集：{len(x_test)}")
    print(f"训练集类别数量：{dict(enumerate(train_counts.tolist()))}")
    print(
        "WeightedRandomSampler 类别逆频率权重："
        f"{dict(enumerate(np.round(class_weights, 6).tolist()))}"
    )
    print(
        "注意：当前数据中 fairness_label=0 是多数类，"
        "逆频率采样会重点增加少数类 fairness_label=2 的抽样概率。"
    )

    for epoch in range(1, EPOCHS + 1):
        loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
        )
        if epoch == 1 or epoch % 10 == 0:
            print(f"Epoch {epoch:03d}/{EPOCHS} - Train Loss: {loss:.6f}")

    y_true, y_pred = predict(model, test_loader, device)
    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )

    print("\nPyTorch 模型测试集结果：")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Macro-F1 : {macro_f1:.4f}")
    print("Classification Report:")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=[0, 1, 2],
            target_names=[
                LABEL_NAMES[0],
                LABEL_NAMES[1],
                LABEL_NAMES[2],
            ],
            digits=4,
            zero_division=0,
        )
    )


if __name__ == "__main__":
    main()
