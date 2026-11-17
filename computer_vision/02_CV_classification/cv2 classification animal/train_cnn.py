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

# В train нет папок классов: класс зашит в имя файла (bear_1.jpg -> bear).
# Метки классов — алфавитный порядок, соответствует формату class_names.csv
# (0..13). Список классов сохраняется в class_names.csv для сверки.
CLASS_NAMES = sorted({
    p.name.split('_')[0].lower()
    for p in TRAIN_DIR.iterdir() if p.is_file() and p.suffix.lower() in
    ('.jpg', '.jpeg', '.png')
})
CLASS_TO_IDX = {cls: idx for idx, cls in enumerate(CLASS_NAMES)}
IDX_TO_CLASS = {v: k for k, v in CLASS_TO_IDX.items()}
print(f'Классы ({len(CLASS_NAMES)}): {CLASS_NAMES}')


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_artifacts_to_drive(files=(), dirs=()):
    """Резервное копирование результатов на Google Drive (Colab).

    Если Drive не подключён, просто пропускает — локальный запуск не ломается.
    Перед запуском в Colab подключите Drive:
        from google.colab import drive; drive.mount('/content/drive')
    """
    import shutil
    drive_root = Path('/content/drive/MyDrive')
    if not drive_root.is_dir():
        print('Google Drive не подключён — артефакты остались локально.')
        return
    dest = drive_root / 'cv-dl' / ROOT.name
    dest.mkdir(parents=True, exist_ok=True)
    for path in map(Path, files):
        if path.exists():
            shutil.copy2(path, dest / path.name)
            print(f'Saved to Drive: {dest / path.name}')
    for d in map(Path, dirs):
        if d.exists():
            target = dest / d.name
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(d, target)
            print(f'Saved to Drive: {target}')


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
    """CNN, не зависящая от входного размера (adaptive pooling)."""

    def __init__(self, num_classes: int):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 512),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        x = self.backbone(x)
        return self.classifier(x)


def parse_label(image_path: Path) -> str:
    """bear_1.jpg -> bear"""
    return image_path.name.split('_')[0].lower()


def build_dataset_rows():
    rows = []
    for image_path in sorted(TRAIN_DIR.iterdir()):
        if image_path.is_file() and image_path.suffix.lower() in \
                ('.jpg', '.jpeg', '.png'):
            label = parse_label(image_path)
            if label not in CLASS_TO_IDX:
                continue
            rows.append((str(image_path.relative_to(ROOT)),
                         CLASS_TO_IDX[label]))
    return rows


def main():
    set_seed()
    rows = build_dataset_rows()
    print(f'Изображений для обучения: {len(rows)}')
    train_rows, val_rows = train_test_split(
        rows,
        test_size=0.15,
        stratify=[label for _, label in rows],
        random_state=42,
    )

    train_transform = transforms.Compose([
        transforms.Resize((160, 160)),
        transforms.RandomCrop(128),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[
                             0.229, 0.224, 0.225]),
    ])
    eval_transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[
                             0.229, 0.224, 0.225]),
    ])

    # У train-датасета своя аугментация, у val/test — без неё
    train_loader = DataLoader(AnimalDataset(
        train_rows, train_transform), batch_size=32, shuffle=True)
    val_loader = DataLoader(AnimalDataset(
        val_rows, eval_transform), batch_size=32, shuffle=False)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SimpleCNN(len(CLASS_NAMES)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)

    best_val_acc = 0.0
    best_state = None
    for epoch in range(1, 31):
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
        scheduler.step()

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
            f'Epoch {epoch:02d} | loss={running_loss / len(train_rows):.4f} '
            f'| val_acc={val_acc:.4f}')

        # сохраняем лучшую модель по val_acc, а не последнюю
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone()
                          for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.to(device)
    torch.save(model.state_dict(), ROOT / 'animal_model.pth')
    print(f'best_val_acc={best_val_acc:.4f}')

    model.eval()
    test_files = sorted(p.name for p in TEST_DIR.iterdir() if p.is_file())
    preds = []
    with torch.no_grad():
        for file_name in test_files:
            image = Image.open(TEST_DIR / file_name).convert('RGB')
            image = eval_transform(image).unsqueeze(0).to(device)
            logits = model(image)
            pred_idx = logits.argmax(dim=1).item()
            preds.append({'FILE_NAME': file_name, 'TARGET': pred_idx})

    pd.DataFrame(preds).to_csv(OUTPUT_CSV, index=False)
    # Дублируем маппинг классов, чтобы можно было сверить с class_names.csv
    pd.DataFrame({'name': CLASS_NAMES,
                  'target': [CLASS_TO_IDX[c] for c in CLASS_NAMES]}
                 ).to_csv(ROOT / 'class_names.csv', index=False)
    print(f'Saved predictions to {OUTPUT_CSV} with {len(preds)} rows')
    save_artifacts_to_drive(
        files=[OUTPUT_CSV, ROOT / 'animal_model.pth',
               ROOT / 'class_names.csv'])


if __name__ == '__main__':
    main()
