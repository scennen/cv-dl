from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

ROOT = Path(__file__).resolve().parent
TRAIN_IMAGES = ROOT / 'train' / 'images'
TRAIN_MASKS = ROOT / 'train' / 'masks'
TEST_IMAGES = ROOT / 'test_64' / 'images'
OUTPUT_DIR = ROOT / 'predictions'
OUTPUT_DIR.mkdir(exist_ok=True)


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class SegmentationDataset(Dataset):
    def __init__(self, image_paths, mask_paths):
        self.image_paths = image_paths
        self.mask_paths = mask_paths

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        mask_path = self.mask_paths[idx]

        image = Image.open(image_path).convert('RGB')
        mask = Image.open(mask_path).convert('L')

        image = transforms.ToTensor()(image)
        mask = transforms.ToTensor()(mask)
        mask = (mask > 0.5).float()
        return image, mask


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
        x = self.pool(x1)
        x2 = self.down2(x)
        x = self.pool(x2)
        x3 = self.down3(x)
        x = self.pool(x3)
        x4 = self.down4(x)

        x = self.up1(x4)
        x = torch.cat([x, x3], dim=1)
        x = self.conv_up1(x)

        x = self.up2(x)
        x = torch.cat([x, x2], dim=1)
        x = self.conv_up2(x)

        x = self.up3(x)
        x = torch.cat([x, x1], dim=1)
        x = self.conv_up3(x)

        return self.out(x)


def make_pairs():
    image_paths = sorted(TRAIN_IMAGES.glob('*.png'))
    mask_paths = []
    for image_path in image_paths:
        mask_name = image_path.name
        mask_path = TRAIN_MASKS / mask_name
        if mask_path.exists():
            mask_paths.append(mask_path)
    return image_paths, mask_paths


def main():
    set_seed()
    image_paths, mask_paths = make_pairs()
    dataset = SegmentationDataset(image_paths, mask_paths)
    loader = DataLoader(dataset, batch_size=8, shuffle=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = UNet().to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(1, 11):
        model.train()
        running_loss = 0.0
        for images, masks in loader:
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, masks)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)

        print(f'Epoch {epoch:02d} | loss={running_loss / len(dataset):.4f}')

    model.eval()
    for image_path in sorted(TEST_IMAGES.glob('*.png')):
        image = Image.open(image_path).convert('RGB')
        tensor = transforms.ToTensor()(image).unsqueeze(0).to(device)
        with torch.no_grad():
            pred = torch.sigmoid(model(tensor)[0, 0]).cpu().numpy()
        pred_mask = (pred > 0.5).astype(np.uint8) * 255
        out_path = OUTPUT_DIR / image_path.name
        Image.fromarray(pred_mask).save(out_path)

    print(f'Saved masks to {OUTPUT_DIR}')


if __name__ == '__main__':
    main()
