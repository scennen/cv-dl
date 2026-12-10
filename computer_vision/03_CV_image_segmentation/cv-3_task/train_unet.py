# Бинарная сегментация изображений питомцев с помощью модели U-Net на PyTorch

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

# ищем gdrive_utils.py в родительских папках, чтобы скрипт работал при любой глубине вложенности
for parent in Path(__file__).resolve().parents:
    if (parent / 'gdrive_utils.py').exists():
        if str(parent) not in sys.path:
            sys.path.append(str(parent))
        break
from gdrive_utils import save_results_to_gdrive

# пути к картинкам, маскам и папке для сохранения предсказанных масок
ROOT = Path(__file__).resolve().parent
TRAIN_IMAGES = ROOT / 'train' / 'images'
TRAIN_MASKS = ROOT / 'train' / 'masks'
TEST_IMAGES = ROOT / 'test_64' / 'images'
OUTPUT_DIR = ROOT / 'predictions'
OUTPUT_DIR.mkdir(exist_ok=True)
SUBMISSION_CSV = ROOT / 'submission.csv'
IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp'}
IMG_SIZE = (128, 128)


def set_seed(seed: int = 42):
    # фиксируем seed для воспроизводимости обучения
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# датасет для загрузки пар (картинка, бинарная маска)
class SegmentationDataset(Dataset):
    def __init__(self, image_paths, mask_paths):
        self.image_paths = image_paths
        self.mask_paths = mask_paths

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        mask_path = self.mask_paths[idx]

        # картинку грузим в RGB, маску — в оттенках серого и приводим к единому размеру
        image = Image.open(image_path).convert('RGB').resize(IMG_SIZE, Image.BILINEAR)
        mask = Image.open(mask_path).convert('L').resize(IMG_SIZE, Image.NEAREST)

        image = transforms.ToTensor()(image)
        mask = transforms.ToTensor()(mask)
        # переводим маску в строго бинарный вид (0 или 1)
        mask = (mask > 0.5).float()
        return image, mask


# базовый блок U-Net: две подряд свертки 3x3 с ReLU
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


# классическая архитектура U-Net с энкодером, декодером и skip-connections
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
        # энкодер: сжимаем размер и запоминаем карты признаков для skip-connections
        x1 = self.down1(x)
        x = self.pool(x1)
        x2 = self.down2(x)
        x = self.pool(x2)
        x3 = self.down3(x)
        x = self.pool(x3)
        x4 = self.down4(x)

        # декодер: увеличиваем разрешение и склеиваем с признаками из энкодера
        x = self.up1(x4)
        x = torch.cat([x, x3], dim=1)
        x = self.conv_up1(x)

        x = self.up2(x)
        x = torch.cat([x, x2], dim=1)
        x = self.conv_up2(x)

        x = self.up3(x)
        x = torch.cat([x, x1], dim=1)
        x = self.conv_up3(x)

        # свертка 1x1 переводит каналы в карту логитов (1 канал на пиксель)
        return self.out(x)


def make_pairs():
    # сопоставляем каждой картинке из train соответствующую .png маску по имени файла
    image_paths = []
    mask_paths = []
    for image_path in sorted(TRAIN_IMAGES.iterdir()):
        if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTS:
            mask_path = TRAIN_MASKS / f'{image_path.stem}.png'
            if mask_path.exists():
                image_paths.append(image_path)
                mask_paths.append(mask_path)
    return image_paths, mask_paths


def rle_encode(mask_np):
    # кодируем бинарную маску в формат RLE (по столбцам, индексация с 1)
    pixels = mask_np.T.flatten()
    pixels = np.concatenate([[0], pixels, [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return ' '.join(str(x) for x in runs)


def main():
    set_seed()
    image_paths, mask_paths = make_pairs()
    dataset = SegmentationDataset(image_paths, mask_paths)
    loader = DataLoader(dataset, batch_size=8, shuffle=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = UNet().to(device)
    # BCEWithLogitsLoss сама применяет sigmoid внутри, поэтому на выходе модели логиты
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    # обучаем U-Net в течение 10 эпох
    for epoch in range(1, 11):
        model.train()
        running_loss = 0.0
        for images, masks in loader:
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad()  # обнуляем градиенты перед шагом
            logits = model(images)
            loss = criterion(logits, masks)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)

        print(f'Epoch {epoch:02d} | loss={running_loss / len(dataset):.4f}')

    # сохраняем веса обученной U-Net на диск
    model_path = ROOT / 'unet_model.pth'
    torch.save(model.state_dict(), model_path)

    # строим маски для тестовых картинок, сохраняем PNG и формируем submission.csv (RLE)
    model.eval()
    submission_rows = []
    test_files = sorted(
        p for p in TEST_IMAGES.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    for image_path in test_files:
        orig_image = Image.open(image_path).convert('RGB')
        orig_size = orig_image.size
        resized = orig_image.resize(IMG_SIZE, Image.BILINEAR)
        tensor = transforms.ToTensor()(resized).unsqueeze(0).to(device)
        with torch.no_grad():
            # переводим логиты в вероятности и применяем порог 0.5
            pred = torch.sigmoid(model(tensor)[0, 0]).cpu().numpy()
        pred_bin = (pred > 0.5).astype(np.uint8)
        # возвращаем маску к исходному размеру тестового изображения
        mask_pil = Image.fromarray(pred_bin * 255).resize(orig_size, Image.NEAREST)
        out_path = OUTPUT_DIR / f'{image_path.stem}.png'
        mask_pil.save(out_path)
        mask_final = (np.array(mask_pil) > 127).astype(np.uint8)
        submission_rows.append({'FILE_NAME': image_path.name, 'TARGET': rle_encode(mask_final)})

    pd.DataFrame(submission_rows).to_csv(SUBMISSION_CSV, index=False)
    print(f'Saved masks to {OUTPUT_DIR} and submission to {SUBMISSION_CSV}')

    # копируем веса модели, маски и submission.csv на Google Диск
    save_results_to_gdrive(
        'CV_03_image_segmentation',
        [model_path, OUTPUT_DIR, SUBMISSION_CSV],
    )


if __name__ == '__main__':
    main()
