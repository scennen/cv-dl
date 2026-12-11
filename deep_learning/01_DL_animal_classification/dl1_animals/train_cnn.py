# Transfer-learning classifier for the ten animal classes.

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms
from torchvision.models import ResNet50_Weights, resnet50

for parent in Path(__file__).resolve().parents:
    if (parent / 'gdrive_utils.py').exists():
        if str(parent) not in sys.path:
            sys.path.append(str(parent))
        break
from gdrive_utils import save_results_to_gdrive

ROOT = Path(__file__).resolve().parent
TRAIN_DIR = ROOT / 'train'
TEST_DIR = ROOT / 'test'
LABEL_MAP_PATH = ROOT / 'label_map.csv'
OUTPUT_CSV = ROOT / 'submission.csv'
MODEL_PATH = ROOT / 'animal_model.pth'
MAPPING_PATH = ROOT / 'class_mapping.json'
IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class AnimalDataset(Dataset):
    def __init__(self, rows, transform=None, is_test=False):
        self.rows = list(rows)
        self.transform = transform
        self.is_test = is_test

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        path, label = self.rows[idx]
        with Image.open(path) as image_file:
            image = image_file.convert('RGB')
        if self.transform is not None:
            image = self.transform(image)
        if self.is_test:
            return image, path.name
        return image, int(label)


def build_rows(class_names, internal_ids):
    rows = []
    for class_name in class_names:
        class_dir = TRAIN_DIR / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(f'Missing class directory: {class_dir}')
        for image_path in sorted(class_dir.iterdir()):
            if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTS:
                rows.append((image_path, internal_ids[class_name]))
    if not rows:
        raise RuntimeError(f'No training images found under {TRAIN_DIR}')
    return rows


def build_transforms(image_size: int):
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(
            image_size, scale=(0.60, 1.0), ratio=(0.75, 1.33),
            interpolation=transforms.InterpolationMode.BICUBIC,
        ),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.18, contrast=0.18, saturation=0.16, hue=0.02),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
        transforms.RandomErasing(p=0.12, scale=(0.02, 0.12)),
    ])
    eval_transform = transforms.Compose([
        transforms.Resize(int(image_size * 1.14), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    return train_transform, eval_transform


def build_model(num_classes: int, pretrained: bool):
    weights = ResNet50_Weights.DEFAULT if pretrained else None
    try:
        model = resnet50(weights=weights)
    except Exception as exc:
        if not pretrained:
            raise
        print(f'Warning: pretrained weights unavailable ({exc}); using random initialization.')
        model = resnet50(weights=None)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(nn.Dropout(p=0.35), nn.Linear(in_features, num_classes))
    return model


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


def main(args):
    set_seed(args.seed)
    if not TRAIN_DIR.is_dir() or not TEST_DIR.is_dir():
        raise FileNotFoundError(f'Expected train and test folders under {ROOT}')

    label_df = pd.read_csv(LABEL_MAP_PATH)
    if not {'name', 'target'}.issubset(label_df.columns):
        raise ValueError('label_map.csv must contain name,target columns')
    class_names = label_df['name'].astype(str).tolist()
    if len(class_names) != len(set(class_names)):
        raise ValueError('label_map.csv contains duplicate class names')
    class_to_target = {
        str(name): int(target)
        for name, target in zip(label_df['name'], label_df['target'])
    }
    internal_ids = {name: idx for idx, name in enumerate(class_names)}
    rows = build_rows(class_names, internal_ids)
    labels = [label for _, label in rows]
    train_rows, val_rows = train_test_split(
        rows, test_size=args.val_ratio, stratify=labels, random_state=args.seed
    )

    train_transform, eval_transform = build_transforms(args.image_size)
    counts = Counter(label for _, label in train_rows)
    sample_weights = torch.tensor(
        [1.0 / np.sqrt(counts[label]) for _, label in train_rows], dtype=torch.double
    )
    sampler = WeightedRandomSampler(
        sample_weights, num_samples=len(sample_weights), replacement=True
    )
    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        AnimalDataset(train_rows, train_transform), batch_size=args.batch_size,
        sampler=sampler, num_workers=args.workers, pin_memory=pin_memory,
        persistent_workers=args.workers > 0,
    )
    val_loader = DataLoader(
        AnimalDataset(val_rows, eval_transform), batch_size=args.batch_size,
        shuffle=False, num_workers=args.workers, pin_memory=pin_memory,
        persistent_workers=args.workers > 0,
    )

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = build_model(len(class_names), pretrained=not args.no_pretrained).to(device)
    optimizer = torch.optim.AdamW(
        [
            {'params': [p for name, p in model.named_parameters() if not name.startswith('fc.')],
             'lr': args.backbone_lr},
            {'params': model.fc.parameters(), 'lr': args.head_lr},
        ],
        weight_decay=1e-4,
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.3, patience=3, min_lr=1e-6
    )

    best_val_acc = -1.0
    best_state = None
    stale_epochs = 0
    print(
        f'device={device} | classes={len(class_names)} | train={len(train_rows)} '
        f'| val={len(val_rows)} | pretrained={not args.no_pretrained}'
    )
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, device, optimizer=optimizer
        )
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)
        scheduler.step(val_acc)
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
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                print(f'Early stopping (best val_acc={best_val_acc:.4f})')
                break

    if best_state is None:
        raise RuntimeError('Training produced no valid checkpoint')
    model.load_state_dict(best_state)
    torch.save(model.state_dict(), MODEL_PATH)
    MAPPING_PATH.write_text(
        json.dumps({'class_names': class_names, 'targets': class_to_target}, indent=2),
        encoding='utf-8',
    )

    test_files = sorted(
        path for path in TEST_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS
    )
    test_loader = DataLoader(
        AnimalDataset([(path, -1) for path in test_files], eval_transform, is_test=True),
        batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
        pin_memory=pin_memory, persistent_workers=args.workers > 0,
    )
    model.eval()
    predictions = []
    with torch.inference_mode():
        for images, file_names in test_loader:
            images = images.to(device, non_blocking=True)
            logits = (model(images) + model(torch.flip(images, dims=(-1,)))) * 0.5
            predicted_ids = logits.argmax(dim=1).cpu().tolist()
            predictions.extend(
                {'FILE_NAME': name, 'TARGET': class_to_target[class_names[idx]]}
                for name, idx in zip(file_names, predicted_ids)
            )

    pd.DataFrame(predictions, columns=['FILE_NAME', 'TARGET']).to_csv(OUTPUT_CSV, index=False)
    print(f'best_val_acc={best_val_acc:.4f} | saved {len(predictions)} rows to {OUTPUT_CSV}')
    save_results_to_gdrive(
        'DL_01_animal_classification',
        [MODEL_PATH, MAPPING_PATH, OUTPUT_CSV],
    )


def parse_args():
    parser = argparse.ArgumentParser(description='Fine-tune ResNet-50 for animal classification.')
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--patience', type=int, default=8)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--image-size', type=int, default=224)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--backbone-lr', type=float, default=7e-5)
    parser.add_argument('--head-lr', type=float, default=7e-4)
    parser.add_argument('--val-ratio', type=float, default=0.15)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--no-pretrained', action='store_true')
    return parser.parse_args()


if __name__ == '__main__':
    main(parse_args())
