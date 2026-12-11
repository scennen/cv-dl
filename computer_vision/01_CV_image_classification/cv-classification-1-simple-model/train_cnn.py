# Train a CIFAR-sized image classifier from scratch (pretrained weights are not used).

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

for parent in Path(__file__).resolve().parents:
    if (parent / 'gdrive_utils.py').exists():
        if str(parent) not in sys.path:
            sys.path.append(str(parent))
        break
from gdrive_utils import save_results_to_gdrive

SEED = 42
DATA_DIR = Path(__file__).resolve().parent
TRAIN_DIR = DATA_DIR / 'train'
TEST_DIR = DATA_DIR / 'test'
CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer']
CLASS_TO_IDX = {label: idx for idx, label in enumerate(CLASSES)}
IMAGE_SIZE = 32


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ImageDataset(Dataset):
    def __init__(self, rows, transform=None, is_test=False):
        self.rows = rows.reset_index(drop=True)
        self.transform = transform
        self.is_test = is_test

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows.iloc[idx]
        base_dir = TEST_DIR if self.is_test else TRAIN_DIR
        with Image.open(base_dir / row['file_name']) as image_file:
            image = image_file.convert('RGB')
        if self.transform is not None:
            image = self.transform(image)
        if self.is_test:
            return image, row['file_name']
        return image, int(row['class_idx'])


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=stride,
            padding=1, bias=False,
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, padding=1, bias=False,
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.activation = nn.ReLU(inplace=True)
        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x):
        residual = self.shortcut(x)
        x = self.activation(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return self.activation(x + residual)


class SimpleCNN(nn.Module):
    """Residual CNN that keeps fine spatial detail in 32x32 inputs."""
    def __init__(self, num_classes: int = len(CLASSES)):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.stage1 = nn.Sequential(ResidualBlock(64, 64), ResidualBlock(64, 64))
        self.stage2 = nn.Sequential(ResidualBlock(64, 128, stride=2), ResidualBlock(128, 128))
        self.stage3 = nn.Sequential(ResidualBlock(128, 256, stride=2), ResidualBlock(256, 256))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(256, num_classes))

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        return self.classifier(self.pool(x).flatten(1))


def build_transforms():
    # Standard CIFAR-10 statistics. Augmentation is only applied to train samples.
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)
    train_transform = transforms.Compose([
        transforms.RandomCrop(IMAGE_SIZE, padding=4, padding_mode='reflect'),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.12),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    eval_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    return train_transform, eval_transform


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_sum = 0.0
    correct = 0
    total = 0

    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()
            loss_sum += loss.item() * images.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

    return loss_sum / max(total, 1), correct / max(total, 1)


def train_model(args):
    df = pd.read_csv(DATA_DIR / 'train.csv')
    required_columns = {'file_name', 'class'}
    if not required_columns.issubset(df.columns):
        raise ValueError(f'train.csv must contain columns {sorted(required_columns)}')

    df = df[df['file_name'].map(lambda name: (TRAIN_DIR / name).is_file())].copy()
    conflicting = df.groupby('file_name')['class'].nunique()
    conflicting = conflicting[conflicting > 1]
    if not conflicting.empty:
        raise ValueError(f'Conflicting labels for {len(conflicting)} image files')
    # train.csv in this task contains repeated rows for some files. Deduplicate
    # before splitting so the same image cannot leak into both train and val.
    df = df.drop_duplicates(subset='file_name').reset_index(drop=True)
    unknown_classes = sorted(set(df['class']) - set(CLASSES))
    if unknown_classes:
        raise ValueError(f'Unknown class labels in train.csv: {unknown_classes}')
    df['class_idx'] = df['class'].map(CLASS_TO_IDX).astype(int)

    class_counts = df['class'].value_counts()
    if (class_counts < 2).any():
        raise ValueError('Each class needs at least two unique images for a stratified split')
    train_df, val_df = train_test_split(
        df,
        test_size=args.val_ratio,
        stratify=df['class_idx'],
        random_state=args.seed,
    )
    train_transform, eval_transform = build_transforms()
    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        ImageDataset(train_df, train_transform), batch_size=args.batch_size,
        shuffle=True, num_workers=args.workers, pin_memory=pin_memory,
        persistent_workers=args.workers > 0,
    )
    val_loader = DataLoader(
        ImageDataset(val_df, eval_transform), batch_size=args.batch_size,
        shuffle=False, num_workers=args.workers, pin_memory=pin_memory,
        persistent_workers=args.workers > 0,
    )

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SimpleCNN().to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-5
    )

    best_val_acc = -1.0
    best_state = None
    epochs_without_improvement = 0
    print(f'device={device} | unique_train={len(train_df)} | val={len(val_df)}')

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, device, optimizer=optimizer
        )
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)
        scheduler.step()
        print(
            f'Epoch {epoch:03d}/{args.epochs} | '
            f'train_loss={train_loss:.4f} train_acc={train_acc:.4f} | '
            f'val_loss={val_loss:.4f} val_acc={val_acc:.4f} | '
            f'lr={optimizer.param_groups[0]["lr"]:.2e}'
        )

        if val_acc > best_val_acc + 1e-5:
            best_val_acc = val_acc
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print(f'Early stopping (best val_acc={best_val_acc:.4f})')
                break

    if best_state is None:
        raise RuntimeError('Training produced no valid checkpoint')
    model.load_state_dict(best_state)
    model_path = DATA_DIR / 'cnn_model.pth'
    torch.save(model.state_dict(), model_path)
    print(f'best_val_acc={best_val_acc:.4f} | saved={model_path}')
    return model, device, eval_transform, model_path


def predict_test(model, device, eval_transform, args):
    test_files = sorted(path.name for path in TEST_DIR.glob('*.png'))
    test_df = pd.DataFrame({'file_name': test_files})
    test_loader = DataLoader(
        ImageDataset(test_df, eval_transform, is_test=True),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == 'cuda',
        persistent_workers=args.workers > 0,
    )

    model.eval()
    results = []
    with torch.inference_mode():
        for images, names in test_loader:
            images = images.to(device, non_blocking=True)
            # Average original and mirrored predictions for a small, deterministic TTA gain.
            logits = (model(images) + model(torch.flip(images, dims=(-1,)))) * 0.5
            predictions = logits.argmax(dim=1).cpu().tolist()
            results.extend((name, CLASSES[idx]) for name, idx in zip(names, predictions))

    output_path = DATA_DIR / 'submission.csv'
    pd.DataFrame(results, columns=['file_name', 'class']).sort_values(
        'file_name'
    ).to_csv(output_path, index=False, header=False)
    print(f'saved_submission={output_path} rows={len(results)}')
    return output_path


def parse_args():
    parser = argparse.ArgumentParser(description='Train the five-class classifier from scratch.')
    parser.add_argument('--epochs', type=int, default=120)
    parser.add_argument('--patience', type=int, default=25)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--lr', type=float, default=2e-3)
    parser.add_argument('--val-ratio', type=float, default=0.15)
    parser.add_argument('--seed', type=int, default=SEED)
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    set_seed(args.seed)
    model, device, eval_transform, model_path = train_model(args)
    submission_path = predict_test(model, device, eval_transform, args)
    save_results_to_gdrive(
        'CV_01_image_classification',
        [model_path, submission_path],
    )
