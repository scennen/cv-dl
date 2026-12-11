# Binary segmentation of Oxford-IIIT Pet images with a validation-driven U-Net.

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

# Make the repository utility importable regardless of the current directory.
for parent in Path(__file__).resolve().parents:
    if (parent / 'gdrive_utils.py').exists():
        if str(parent) not in sys.path:
            sys.path.append(str(parent))
        break
from gdrive_utils import save_results_to_gdrive

ROOT = Path(__file__).resolve().parent
TRAIN_IMAGES = ROOT / 'train' / 'images'
TRAIN_MASKS = ROOT / 'train' / 'masks'
TEST_IMAGES = ROOT / 'test_64' / 'images'
OUTPUT_DIR = ROOT / 'predictions'
SUBMISSION_CSV = ROOT / 'submission.csv'
MODEL_PATH = ROOT / 'unet_model.pth'
THRESHOLD_PATH = ROOT / 'best_threshold.txt'
IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp'}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def binary_pet_mask(mask: np.ndarray) -> np.ndarray:
    """Convert an Oxford-IIIT Pet trimap or a binary mask to {0, 1}.

    Oxford trimaps use 1=pet, 2=boundary, 3=background.  Treating those
    uint8 values as normalized grayscale (and thresholding at 0.5) turns every
    pixel into background, which was the main reason the old trainer learned
    empty masks.
    """
    if mask.ndim == 3:
        mask = mask[..., 0]
    mask = np.asarray(mask)
    values = np.unique(mask)

    # Preserve class IDs: 1 is the foreground pet; boundary/background are 0.
    has_trimap_labels = (
        values.size > 0
        and values.max() <= 3
        and (np.any(values == 2) or np.any(values == 3))
    )
    if has_trimap_labels:
        return (mask == 1).astype(np.uint8)

    # A 0/1 binary mask, or a conventional 0/255 mask.
    if values.size and values.max() <= 1:
        return (mask > 0).astype(np.uint8)
    if values.size:
        return (mask > (float(values.min()) + float(values.max())) / 2).astype(np.uint8)
    return np.zeros(mask.shape, dtype=np.uint8)


class SegmentationDataset(Dataset):
    def __init__(self, image_paths, image_size: int, augment: bool = False):
        self.image_paths = list(image_paths)
        self.image_size = image_size
        self.augment = augment
        self.color_jitter = transforms.ColorJitter(
            brightness=0.15, contrast=0.15, saturation=0.12, hue=0.02
        )

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        mask_path = TRAIN_MASKS / f'{image_path.stem}.png'

        with Image.open(image_path) as image_file:
            image = image_file.convert('RGB').resize(
                (self.image_size, self.image_size), Image.Resampling.BILINEAR
            )
        with Image.open(mask_path) as mask_file:
            raw_mask = np.asarray(mask_file).copy()
            if raw_mask.ndim == 3:
                raw_mask = np.asarray(mask_file.convert('L')).copy()
        mask = Image.fromarray(binary_pet_mask(raw_mask) * 255).resize(
            (self.image_size, self.image_size), Image.Resampling.NEAREST
        )

        if self.augment:
            if random.random() < 0.5:
                image = TF.hflip(image)
                mask = TF.hflip(mask)
            if random.random() < 0.5:
                angle = random.uniform(-15.0, 15.0)
                image = TF.rotate(
                    image, angle, interpolation=InterpolationMode.BILINEAR, fill=0
                )
                mask = TF.rotate(
                    mask, angle, interpolation=InterpolationMode.NEAREST, fill=0
                )
            image = self.color_jitter(image)

        image_tensor = TF.to_tensor(image)
        image_tensor = TF.normalize(image_tensor, IMAGENET_MEAN, IMAGENET_STD)
        mask_tensor = torch.from_numpy(
            (np.asarray(mask).copy() > 127).astype(np.float32)
        ).unsqueeze(0)
        return image_tensor, mask_tensor


class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    """Five-level U-Net with skip connections and a raw-logit output."""
    def __init__(self, in_channels: int = 3, out_channels: int = 1, base: int = 32):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.enc1 = DoubleConv(in_channels, base)
        self.enc2 = DoubleConv(base, base * 2)
        self.enc3 = DoubleConv(base * 2, base * 4)
        self.enc4 = DoubleConv(base * 4, base * 8)
        self.bottleneck = DoubleConv(base * 8, base * 16)

        self.up4 = nn.ConvTranspose2d(base * 16, base * 8, kernel_size=2, stride=2)
        self.dec4 = DoubleConv(base * 16, base * 8)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(base * 2, base)
        self.out = nn.Conv2d(base, out_channels, kernel_size=1)

    def forward(self, x):
        x1 = self.enc1(x)
        x2 = self.enc2(self.pool(x1))
        x3 = self.enc3(self.pool(x2))
        x4 = self.enc4(self.pool(x3))
        x = self.bottleneck(self.pool(x4))

        x = self.dec4(torch.cat((self.up4(x), x4), dim=1))
        x = self.dec3(torch.cat((self.up3(x), x3), dim=1))
        x = self.dec2(torch.cat((self.up2(x), x2), dim=1))
        x = self.dec1(torch.cat((self.up1(x), x1), dim=1))
        return self.out(x)


def dice_bce_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, targets)
    probs = torch.sigmoid(logits)
    dims = (1, 2, 3)
    intersection = (probs * targets).sum(dims)
    denominator = probs.sum(dims) + targets.sum(dims)
    dice = (2.0 * intersection + 1.0) / (denominator + 1.0)
    return 0.5 * bce + 0.5 * (1.0 - dice.mean())


def evaluate(model, loader, device):
    thresholds = torch.arange(0.30, 0.701, 0.05, device=device)
    dice_sums = torch.zeros_like(thresholds)
    total_images = 0
    loss_sum = 0.0

    model.eval()
    with torch.inference_mode():
        for images, masks in loader:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            logits = model(images)
            flipped_logits = torch.flip(model(torch.flip(images, dims=(-1,))), dims=(-1,))
            logits = (logits + flipped_logits) * 0.5
            loss_sum += dice_bce_loss(logits, masks).item() * images.size(0)
            probs = torch.sigmoid(logits)
            dims = (2, 3, 4)
            targets = masks.unsqueeze(1)
            for i, threshold in enumerate(thresholds):
                predictions = (probs.unsqueeze(1) > threshold)
                intersection = (predictions & targets.bool()).sum(dims).float()
                denominator = predictions.sum(dims).float() + targets.sum(dims).float()
                per_image_dice = (2.0 * intersection + 1.0) / (denominator + 1.0)
                dice_sums[i] += per_image_dice.sum().item()
            total_images += images.size(0)

    dice_scores = dice_sums / max(total_images, 1)
    best_idx = int(dice_scores.argmax().item())
    return (
        loss_sum / max(total_images, 1),
        float(dice_scores[best_idx].item()),
        float(thresholds[best_idx].item()),
    )


def make_pairs():
    if not TRAIN_IMAGES.is_dir() or not TRAIN_MASKS.is_dir():
        raise FileNotFoundError(
            f'Expected image and mask directories: {TRAIN_IMAGES} and {TRAIN_MASKS}'
        )
    image_paths = sorted(
        path for path in TRAIN_IMAGES.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS
    )
    pairs = [(path, TRAIN_MASKS / f'{path.stem}.png') for path in image_paths]
    missing = [str(image) for image, mask in pairs if not mask.exists()]
    if missing:
        raise FileNotFoundError(
            f'{len(missing)} training images have no matching PNG mask; '
            f'first missing pair starts with {missing[0]}'
        )
    return [image for image, _ in pairs]


def train_model(args):
    if args.image_size < 32 or args.image_size % 16 != 0:
        raise ValueError('--image-size must be a multiple of 16 and at least 32')
    if not 0.0 < args.val_ratio < 1.0:
        raise ValueError('--val-ratio must be between 0 and 1')
    image_paths = make_pairs()
    if len(image_paths) < 2:
        raise RuntimeError(f'Need at least two image/mask pairs, found {len(image_paths)}')
    train_paths, val_paths = train_test_split(
        image_paths, test_size=args.val_ratio, random_state=args.seed, shuffle=True
    )

    train_loader = DataLoader(
        SegmentationDataset(train_paths, args.image_size, augment=True),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=args.workers > 0,
    )
    val_loader = DataLoader(
        SegmentationDataset(val_paths, args.image_size, augment=False),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=args.workers > 0,
    )

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = UNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=4, min_lr=1e-6
    )

    best_dice = -1.0
    best_threshold = 0.5
    best_state = None
    epochs_without_improvement = 0
    print(f'device={device} | train={len(train_paths)} | val={len(val_paths)}')

    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        for images, masks in train_loader:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = dice_bce_loss(logits, masks)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            loss_sum += loss.item() * images.size(0)

        train_loss = loss_sum / len(train_paths)
        val_loss, val_dice, val_threshold = evaluate(model, val_loader, device)
        scheduler.step(val_dice)
        current_lr = optimizer.param_groups[0]['lr']
        print(
            f'Epoch {epoch:03d}/{args.epochs} | '
            f'train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | '
            f'val_dice={val_dice:.4f} @ threshold={val_threshold:.2f} | '
            f'lr={current_lr:.2e}'
        )

        if val_dice > best_dice + 1e-5:
            best_dice = val_dice
            best_threshold = val_threshold
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print(f'Early stopping after {epoch} epochs (best Dice={best_dice:.4f})')
                break

    if best_state is None:
        raise RuntimeError('Training produced no valid checkpoint')
    model.load_state_dict(best_state)
    torch.save(model.state_dict(), MODEL_PATH)
    THRESHOLD_PATH.write_text(f'{best_threshold:.4f}\n', encoding='utf-8')
    print(f'best_val_dice={best_dice:.4f} | threshold={best_threshold:.2f}')
    return model, best_threshold, device


def rle_encode(mask_np: np.ndarray) -> str:
    # Kaggle-style RLE: column-major order, 1-based start positions.
    pixels = mask_np.T.reshape(-1).astype(np.uint8)
    pixels = np.concatenate(([0], pixels, [0]))
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return ' '.join(str(value) for value in runs)


def predict_test(model, threshold: float, device, image_size: int):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if not TEST_IMAGES.is_dir():
        raise FileNotFoundError(f'Test image directory not found: {TEST_IMAGES}')

    model.eval()
    rows = []
    test_files = sorted(
        path for path in TEST_IMAGES.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS
    )
    with torch.inference_mode():
        for image_path in test_files:
            with Image.open(image_path) as image_file:
                original = image_file.convert('RGB')
                original_size = original.size
                resized = original.resize((image_size, image_size), Image.Resampling.BILINEAR)
            tensor = TF.to_tensor(resized)
            tensor = TF.normalize(tensor, IMAGENET_MEAN, IMAGENET_STD).unsqueeze(0).to(device)
            logits = model(tensor)
            # Horizontal-flip test-time augmentation reduces orientation variance.
            flipped_logits = torch.flip(model(torch.flip(tensor, dims=(-1,))), dims=(-1,))
            probability = torch.sigmoid((logits + flipped_logits) * 0.5)[0, 0].cpu().numpy()
            pred = (probability > threshold).astype(np.uint8)

            mask = Image.fromarray(pred * 255).resize(original_size, Image.Resampling.NEAREST)
            mask_np = (np.asarray(mask) > 127).astype(np.uint8)
            mask.save(OUTPUT_DIR / f'{image_path.stem}.png')
            rows.append({'FILE_NAME': image_path.name, 'TARGET': rle_encode(mask_np)})

    pd.DataFrame(rows, columns=['FILE_NAME', 'TARGET']).to_csv(SUBMISSION_CSV, index=False)
    print(f'Saved {len(rows)} predictions to {SUBMISSION_CSV} and masks to {OUTPUT_DIR}')


def parse_args():
    parser = argparse.ArgumentParser(description='Train a validation-driven pet U-Net.')
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--patience', type=int, default=12)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--image-size', type=int, default=256)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--val-ratio', type=float, default=0.1)
    parser.add_argument('--seed', type=int, default=42)
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    set_seed(args.seed)
    model, best_threshold, device = train_model(args)
    predict_test(model, best_threshold, device, args.image_size)
    save_results_to_gdrive(
        'CV_03_image_segmentation',
        [MODEL_PATH, THRESHOLD_PATH, OUTPUT_DIR, SUBMISSION_CSV],
    )
