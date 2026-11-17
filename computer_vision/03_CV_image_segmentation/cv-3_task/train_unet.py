"""CV Lab 3: бинарная сегментация питомцев (Oxford pets).

Обучает UNet с нуля и формирует submission.csv:
    FILE_NAME,TARGET
    <имя теста>,<RLE бинарной маски>

Особенности:
- train-изображения разного размера, тест — 64x64, поэтому всё
  приводится к 64x64 (тот же масштаб, что у теста);
- валидационный сплит 10%, метрика Dice (F1), как в задании;
- RLE: column-major (Kaggle-стиль), как в базовом ноутбуке-шаблоне.
"""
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
TRAIN_IMAGES = ROOT / 'train' / 'images'
TRAIN_MASKS = ROOT / 'train' / 'masks'
TEST_IMAGES = ROOT / 'test_64' / 'images'
OUTPUT_CSV = ROOT / 'submission.csv'

IMG_SIZE = 64          # совпадает с размером тестовых изображений
VAL_FRACTION = 0.1
EPOCHS = 25
BATCH = 32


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


class SegmentationDataset(Dataset):
    def __init__(self, pairs, transform=None):
        self.pairs = pairs              # [(img_path, mask_path), ...]
        self.transform = transform

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        image_path, mask_path = self.pairs[idx]
        image = Image.open(image_path).convert('RGB')
        mask = Image.open(mask_path).convert('L')

        # Синхронный ресайз картинки и маски
        image = image.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
        mask = mask.resize((IMG_SIZE, IMG_SIZE), Image.NEAREST)

        image = transforms.ToTensor()(image)
        mask = torch.from_numpy(
            (np.array(mask, dtype=np.float32) > 127).astype(np.float32))
        return image, mask


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.down1 = DoubleConv(3, 32)
        self.down2 = DoubleConv(32, 64)
        self.down3 = DoubleConv(64, 128)
        self.down4 = DoubleConv(128, 256)

        self.pool = nn.MaxPool2d(2)
        self.up1 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.up3 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)

        self.conv_up1 = DoubleConv(256, 128)
        self.conv_up2 = DoubleConv(128, 64)
        self.conv_up3 = DoubleConv(64, 32)
        self.out = nn.Conv2d(32, 1, kernel_size=1)

    def forward(self, x):
        x1 = self.down1(x)
        x2 = self.down2(self.pool(x1))
        x3 = self.down3(self.pool(x2))
        x4 = self.down4(self.pool(x3))

        x = torch.cat([self.up1(x4), x3], dim=1)
        x = self.conv_up1(x)
        x = torch.cat([self.up2(x), x2], dim=1)
        x = self.conv_up2(x)
        x = torch.cat([self.up3(x), x1], dim=1)
        x = self.conv_up3(x)
        return self.out(x)


def make_pairs():
    """Пары (изображение, маска). У train изображения .jpg, маски .png."""
    pairs = []
    for image_path in sorted(TRAIN_IMAGES.glob('*.jpg')):
        mask_path = TRAIN_MASKS / (image_path.stem + '.png')
        if mask_path.exists():
            pairs.append((image_path, mask_path))
    return pairs


def dice_score(pred_mask: np.ndarray, true_mask: np.ndarray) -> float:
    """F1 (Dice) попиксельно; оба пустых -> 1.0 (как в задании)."""
    intersection = np.logical_and(pred_mask, true_mask).sum()
    denom = pred_mask.sum() + true_mask.sum()
    if denom == 0:
        return 1.0
    return 2.0 * intersection / denom


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    dices = []
    for images, masks in loader:
        images, masks = images.to(device), masks.to(device)
        probs = torch.sigmoid(model(images))
        pred = (probs > 0.5).cpu().numpy()
        true = masks.cpu().numpy()
        for p, t in zip(pred, true):
            dices.append(dice_score(p[0], t[0]))
    return float(np.mean(dices))


def rle_encode(mask: np.ndarray) -> str:
    """Column-major RLE (Kaggle-стиль), как в ноутбуке-шаблоне.

    mask: 2D numpy (H, W), бинарная. Возвращает 'start length ...'.
    """
    pixels = mask.T.flatten()
    pixels = np.concatenate([[0], pixels.astype(np.uint8), [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return ' '.join(str(int(x)) for x in runs)


def main():
    set_seed()
    pairs = make_pairs()
    print(f'Найдено пар изображение/маска: {len(pairs)}')
    train_pairs, val_pairs = train_test_split(
        pairs, test_size=VAL_FRACTION, random_state=42)

    train_loader = DataLoader(SegmentationDataset(train_pairs),
                              batch_size=BATCH, shuffle=True,
                              num_workers=0, pin_memory=True)
    val_loader = DataLoader(SegmentationDataset(val_pairs),
                            batch_size=BATCH, shuffle=False,
                            num_workers=0, pin_memory=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = UNet().to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    best_dice = 0.0
    best_state = None
    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        for images, masks in train_loader:
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, masks.unsqueeze(1))
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)

        val_dice = validate(model, val_loader, device)
        print(f'Epoch {epoch:02d} | loss={running_loss / len(train_pairs):.4f}'
              f' | val_dice={val_dice:.4f}')

        if val_dice > best_dice:
            best_dice = val_dice
            best_state = {k: v.cpu().clone()
                          for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    torch.save(model.state_dict(), ROOT / 'unet_model.pth')
    print(f'best_val_dice={best_dice:.4f}')

    # Предсказания на тесте + RLE -> submission.csv
    model.eval()
    rows = []
    test_paths = sorted(TEST_IMAGES.glob('*.jpg'))
    print(f'Тестовых изображений: {len(test_paths)}')
    with torch.no_grad():
        for image_path in test_paths:
            image = Image.open(image_path).convert('RGB')
            tensor = transforms.ToTensor()(image).unsqueeze(0).to(device)
            probs = torch.sigmoid(model(tensor))[0, 0].cpu().numpy()
            pred_mask = (probs > 0.5).astype(np.uint8)
            rows.append({'FILE_NAME': image_path.name,
                         'TARGET': rle_encode(pred_mask)})

    pd.DataFrame(rows).to_csv(OUTPUT_CSV, index=False)
    print(f'Saved {len(rows)} predictions to {OUTPUT_CSV}')
    save_artifacts_to_drive(
        files=[OUTPUT_CSV, ROOT / 'unet_model.pth'])


if __name__ == '__main__':
    main()
