# Обучение простой сверточной сети (CNN) с нуля для классификации картинок 32x32 по 5 классам

import os
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

# ищем gdrive_utils.py в родительских папках, чтобы скрипт работал при любой глубине вложенности
for parent in Path(__file__).resolve().parents:
    if (parent / 'gdrive_utils.py').exists():
        if str(parent) not in sys.path:
            sys.path.append(str(parent))
        break
from gdrive_utils import save_results_to_gdrive

# фиксируем seed, чтобы результаты обучения воспроизводились
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# пути к данным и список целевых классов
DATA_DIR = Path(__file__).resolve().parent
TRAIN_DIR = DATA_DIR / 'train'
TEST_DIR = DATA_DIR / 'test'
CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer']
CLASS_TO_IDX = {label: idx for idx, label in enumerate(CLASSES)}


def set_seed():
    # сбрасываем seed перед запуском пайплайна
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


# датасет для загрузки картинок из train или test
class ImageDataset(Dataset):
    def __init__(self, df, transform=None, is_test=False):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.is_test = is_test

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = TRAIN_DIR / \
            row['file_name'] if not self.is_test else TEST_DIR / row['file_name']
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        # для теста возвращаем имя файла (нужно для submission.csv), для обучения — метку класса
        if self.is_test:
            return image, row['file_name']
        label = CLASS_TO_IDX[row['class']]
        return image, label


# простая CNN: 4 сверточных блока + полносвязный классификатор
class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.conv4 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(128)

        self.pool = nn.MaxPool2d(2)
        self.dropout = nn.Dropout(0.25)
        # после 4 пулингов размер 32x32 сжимается до 2x2
        self.fc1 = nn.Linear(128 * 2 * 2, 256)
        self.fc2 = nn.Linear(256, len(CLASSES))

    def forward(self, x):
        # прогоняем через сверточные блоки: Conv -> BatchNorm -> ReLU -> MaxPool
        x = self.pool(torch.relu(self.bn1(self.conv1(x))))
        x = self.pool(torch.relu(self.bn2(self.conv2(x))))
        x = self.pool(torch.relu(self.bn3(self.conv3(x))))
        x = self.pool(torch.relu(self.bn4(self.conv4(x))))
        # вытягиваем карты признаков в вектор и подаем в классификатор
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x


# перевод картинки в тензор и нормализация в диапазон [-1, 1]
class ToTensor:
    def __call__(self, image):
        image = np.array(image, dtype=np.float32) / 255.0
        image = torch.from_numpy(image.transpose(2, 0, 1))
        image = (image - 0.5) / 0.5
        return image


def train_model():
    # читаем разметку и оставляем только реально существующие файлы из train/
    df = pd.read_csv(DATA_DIR / 'train.csv')
    df = df[df['file_name'].apply(lambda f: (TRAIN_DIR / f).exists())].copy()
    # делим на train и val (85% / 15%) с сохранением баланса классов
    train_df, val_df = train_test_split(
        df,
        test_size=0.15,
        stratify=df['class'],
        random_state=42,
    )

    train_loader = DataLoader(
        ImageDataset(train_df, transform=ToTensor()),
        batch_size=128,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        ImageDataset(val_df, transform=ToTensor()),
        batch_size=128,
        shuffle=False,
        num_workers=0,
    )

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SimpleCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    best_val_acc = 0.0
    best_state = None

    # цикл обучения на 15 эпох
    for epoch in range(1, 16):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()  # обнуляем градиенты с прошлого шага
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)

        train_loss = running_loss / len(train_df)

        # оценка точности на валидации (без расчета градиентов)
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                preds = outputs.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        val_acc = correct / total
        print(
            f'Epoch {epoch:02d} | train_loss={train_loss:.4f} | val_acc={val_acc:.4f}')

        # сохраняем веса, если качество на валидации улучшилось
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone()
                          for k, v in model.state_dict().items()}

    # возвращаем лучшие веса и сохраняем итоговую модель
    if best_state is not None:
        model.load_state_dict(best_state)

    torch.save(model.state_dict(), DATA_DIR / 'cnn_model.pth')
    print(f'best_val_acc={best_val_acc:.4f}')
    return model


def predict_test(model):
    # собираем тестовые файлы и прогоняем через обученную модель
    device = next(model.parameters()).device
    test_files = sorted(p.name for p in TEST_DIR.glob('*.png'))
    test_df = pd.DataFrame({'file_name': test_files})
    test_loader = DataLoader(
        ImageDataset(test_df, transform=ToTensor(), is_test=True),
        batch_size=128,
        shuffle=False,
        num_workers=0,
    )

    model.eval()
    results = []
    with torch.no_grad():
        for images, names in test_loader:
            outputs = model(images.to(device))
            preds = outputs.argmax(dim=1)
            for name, pred_idx in zip(names, preds.tolist()):
                results.append((name, CLASSES[pred_idx]))

    # сохраняем предсказания в csv без заголовка (по формату задачи)
    results_df = pd.DataFrame(results, columns=['file_name', 'class'])
    results_df = results_df.sort_values('file_name').reset_index(drop=True)
    submission_path = DATA_DIR / 'submission.csv'
    results_df.to_csv(submission_path, index=False, header=False)
    print(f'saved_submission={submission_path} rows={len(results_df)}')
    return results_df


if __name__ == '__main__':
    set_seed()
    model = train_model()
    predict_test(model)
    # после обучения и инференса сохраняем веса модели и submission.csv на Google Диск
    save_results_to_gdrive(
        'CV_01_image_classification',
        [DATA_DIR / 'cnn_model.pth', DATA_DIR / 'submission.csv'],
    )
