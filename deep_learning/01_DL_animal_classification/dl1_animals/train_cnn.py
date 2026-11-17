from pathlib import Path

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
TEST_DIR = ROOT / 'test'
LABEL_MAP_PATH = ROOT / 'label_map.csv'
OUTPUT_CSV = ROOT / 'submission.csv'

label_df = pd.read_csv(LABEL_MAP_PATH)
CLASS_NAMES = label_df['name'].tolist()
CLASS_TO_IDX = {name: int(target) for name, target in zip(
    label_df['name'], label_df['target'])}
IDX_TO_CLASS = {v: k for k, v in CLASS_TO_IDX.items()}


def set_seed(seed: int = 42):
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
    def __init__(self, rows, transform=None):
        self.rows = rows
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        rel_path, label = self.rows[idx]
        image = Image.open(ROOT / rel_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, int(label)


class AnimalCNN(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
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
        x = self.features(x)
        return self.classifier(x)


def build_rows():
    rows = []
    for class_name in CLASS_NAMES:
        class_dir = TRAIN_DIR / class_name
        if class_dir.exists():
            for file_path in sorted(class_dir.iterdir()):
                if file_path.is_file():
                    rows.append((str(file_path.relative_to(ROOT)),
                                CLASS_TO_IDX[class_name]))
    return rows


def main():
    set_seed()
    rows = build_rows()
    train_rows, val_rows = train_test_split(
        rows,
        test_size=0.15,
        stratify=[label for _, label in rows],
        random_state=42,
    )

    train_transform = transforms.Compose([
        transforms.Resize((144, 144)),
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

    train_loader = DataLoader(AnimalDataset(
        train_rows, train_transform), batch_size=32, shuffle=True)
    val_loader = DataLoader(AnimalDataset(
        val_rows, eval_transform), batch_size=32, shuffle=False)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = AnimalCNN(len(CLASS_NAMES)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    best_val_acc = 0.0
    best_state = None

    for epoch in range(1, 16):
        model.train()
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device)
                logits = model(images)
                preds = logits.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        val_acc = correct / total if total else 0.0
        print(f'Epoch {epoch:02d} | val_acc={val_acc:.4f}')

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone()
                          for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    torch.save(model.state_dict(), ROOT / 'animal_model.pth')

    model.eval()
    test_files = sorted(p.name for p in TEST_DIR.iterdir() if p.is_file())
    rows_out = []
    with torch.no_grad():
        for file_name in test_files:
            image = Image.open(TEST_DIR / file_name).convert('RGB')
            image = eval_transform(image).unsqueeze(0).to(device)
            pred_idx = model(image).argmax(dim=1).item()
            rows_out.append({'id': file_name, 'label': pred_idx})

    # Формат по заданию: id,label (пример в README)
    pd.DataFrame(rows_out).to_csv(OUTPUT_CSV, index=False)
    print(f'Saved {len(rows_out)} predictions to {OUTPUT_CSV}')
    save_artifacts_to_drive(
        files=[OUTPUT_CSV, ROOT / 'animal_model.pth'])


if __name__ == '__main__':
    main()
