from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

ROOT = Path(__file__).resolve().parent
TRAIN_DIR = ROOT / 'train'
TEST_DIR = ROOT / 'test_new'
OUTPUT_CSV = ROOT / 'submission.csv'

CLASS_NAMES = sorted([p.name for p in TRAIN_DIR.iterdir() if p.is_dir()])
CLASS_TO_IDX = {cls: idx for idx, cls in enumerate(CLASS_NAMES)}
IDX_TO_CLASS = {v: k for k, v in CLASS_TO_IDX.items()}


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class AnimalDataset(Dataset):
    def __init__(self, file_list, transform=None):
        self.file_list = file_list
        self.transform = transform

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        rel_path, label = self.file_list[idx]
        image = Image.open(ROOT / rel_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, label


class SimpleCNN(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 16 * 16, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.backbone(x)
        return self.classifier(x)


def build_dataset_rows():
    rows = []
    for class_name, idx in CLASS_TO_IDX.items():
        class_dir = TRAIN_DIR / class_name
        for image_path in sorted(class_dir.iterdir()):
            if image_path.is_file():
                rows.append((str(image_path.relative_to(ROOT)), idx))
    return rows


def main():
    set_seed()
    rows = build_dataset_rows()
    train_rows, val_rows = train_test_split(
        rows,
        test_size=0.15,
        stratify=[label for _, label in rows],
        random_state=42,
    )

    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[
                             0.229, 0.224, 0.225]),
    ])

    train_loader = DataLoader(AnimalDataset(
        train_rows, transform), batch_size=32, shuffle=True)
    val_loader = DataLoader(AnimalDataset(
        val_rows, transform), batch_size=32, shuffle=False)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SimpleCNN(len(CLASS_NAMES)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(1, 16):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)

        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                logits = model(images)
                preds = logits.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        val_acc = correct / total if total else 0.0
        print(
            f'Epoch {epoch:02d} | loss={running_loss / len(train_rows):.4f} | val_acc={val_acc:.4f}')

    model.eval()
    test_files = sorted(p.name for p in TEST_DIR.iterdir() if p.is_file())
    preds = []
    with torch.no_grad():
        for file_name in test_files:
            image = Image.open(TEST_DIR / file_name).convert('RGB')
            image = transform(image).unsqueeze(0).to(device)
            logits = model(image)
            pred_idx = logits.argmax(dim=1).item()
            preds.append({'FILE_NAME': file_name, 'TARGET': pred_idx})

    pd.DataFrame(preds).to_csv(OUTPUT_CSV, index=False)
    print(f'Saved predictions to {OUTPUT_CSV} with {len(preds)} rows')


if __name__ == '__main__':
    main()
