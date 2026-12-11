# Transfer-learning classifier for the 14-species animal dataset.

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
from torchvision.models import ResNet18_Weights, resnet18

for parent in Path(__file__).resolve().parents:
    if (parent / 'gdrive_utils.py').exists():
        if str(parent) not in sys.path:
            sys.path.append(str(parent))
        break
from gdrive_utils import save_results_to_gdrive

ROOT = Path(__file__).resolve().parent
TRAIN_DIR = ROOT / 'train'
TEST_DIR = ROOT / 'test_new'
OUTPUT_CSV = ROOT / 'submission.csv'
MODEL_PATH = ROOT / 'animal_cv2_model.pth'
MAPPING_PATH = ROOT / 'class_mapping.json'
IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def discover_classes():
    if not TRAIN_DIR.is_dir():
        raise FileNotFoundError(f'Training directory not found: {TRAIN_DIR}')
    class_dirs = sorted(path.name for path in TRAIN_DIR.iterdir() if path.is_dir())
    if class_dirs:
        class_names = class_dirs
    else:
        class_names = sorted({
            path.stem.split('_')[0]
            for path in TRAIN_DIR.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTS
        })
    if len(class_names) < 2:
        raise RuntimeError(f'Could not discover classes under {TRAIN_DIR}')

    # The task notebook uses class_names.csv; using alphabetical indices instead
    # can silently create a valid-looking submission with incorrect target IDs.
    mapping_path = ROOT / 'class_names.csv'
    if mapping_path.exists():
        mapping_df = pd.read_csv(mapping_path)
        name_column = 'name' if 'name' in mapping_df.columns else mapping_df.columns[0]
        target_column = next(
            (column for column in ('target', 'label', 'class_id')
             if column in mapping_df.columns),
            None,
        )
        if target_column is None:
            raise ValueError(
                f'{mapping_path} must have a target/label/class_id column'
            )
        try:
            output_ids = {
                str(row[name_column]): int(row[target_column])
                for _, row in mapping_df.iterrows()
            }
        except (TypeError, ValueError) as exc:
            raise ValueError(f'Class IDs in {mapping_path} must be integers') from exc
        missing = sorted(set(class_names) - set(output_ids))
        if missing:
            raise ValueError(f'Classes missing from {mapping_path}: {missing}')
        output_ids = {name: output_ids[name] for name in class_names}
    else:
        # Backwards-compatible fallback when the optional mapping file is absent.
        output_ids = {name: idx for idx, name in enumerate(class_names)}
        print('class_names.csv not found; submission IDs use sorted class names')

    internal_ids = {name: idx for idx, name in enumerate(class_names)}
    return class_names, internal_ids, output_ids


def class_from_filename(stem: str, class_names):
    # Longest-prefix matching also supports multiword classes such as sea_lion.
    for class_name in sorted(class_names, key=len, reverse=True):
        if stem == class_name or stem.startswith(f'{class_name}_'):
            return class_name
    raise ValueError(f'Cannot infer class from filename: {stem}')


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
    class_dirs = [TRAIN_DIR / name for name in class_names]
    if all(path.is_dir() for path in class_dirs):
        for class_name in class_names:
            for image_path in sorted((TRAIN_DIR / class_name).iterdir()):
                if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTS:
                    rows.append((image_path, internal_ids[class_name]))
    else:
        for image_path in sorted(TRAIN_DIR.iterdir()):
            if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTS:
                class_name = class_from_filename(image_path.stem, class_names)
                rows.append((image_path, internal_ids[class_name]))
    if not rows:
        raise RuntimeError(f'No training images found under {TRAIN_DIR}')
    return rows


def build_transforms(image_size: int):
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(
            image_size, scale=(0.65, 1.0), ratio=(0.8, 1.25),
            interpolation=transforms.InterpolationMode.BICUBIC,
        ),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.18, contrast=0.18, saturation=0.16, hue=0.02),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
        transforms.RandomErasing(p=0.1, scale=(0.02, 0.12)),
    ])
    eval_transform = transforms.Compose([
        transforms.Resize(int(image_size * 1.14), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    return train_transform, eval_transform


def build_model(num_classes: int, pretrained: bool):
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    try:
        model = resnet18(weights=weights)
    except Exception as exc:
        if not pretrained:
            raise
        print(f'Warning: pretrained weights unavailable ({exc}); using random initialization.')
        model = resnet18(weights=None)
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
    class_names, internal_ids, output_ids = discover_classes()
    rows = build_rows(class_names, internal_ids)
    labels = [label for _, label in rows]
    train_rows, val_rows = train_test_split(
        rows, test_size=args.val_ratio, stratify=labels, random_state=args.seed
    )
    train_transform, eval_transform = build_transforms(args.image_size)
    pin_memory = torch.cuda.is_available()

    counts = Counter(label for _, label in train_rows)
    # Mild class balancing reduces bias toward the largest species without
    # letting a handful of rare examples dominate training.
    sample_weights = torch.tensor(
        [1.0 / np.sqrt(counts[label]) for _, label in train_rows], dtype=torch.double
    )
    sampler = WeightedRandomSampler(
        sample_weights, num_samples=len(sample_weights), replacement=True
    )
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
        json.dumps({'class_names': class_names, 'submission_ids': output_ids}, indent=2),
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
                {'FILE_NAME': name, 'TARGET': output_ids[class_names[idx]]}
                for name, idx in zip(file_names, predicted_ids)
            )

    pd.DataFrame(predictions, columns=['FILE_NAME', 'TARGET']).to_csv(OUTPUT_CSV, index=False)
    print(f'best_val_acc={best_val_acc:.4f} | saved {len(predictions)} rows to {OUTPUT_CSV}')
    save_results_to_gdrive(
        'CV_02_animal_classification',
        [MODEL_PATH, MAPPING_PATH, OUTPUT_CSV],
    )


def parse_args():
    parser = argparse.ArgumentParser(description='Fine-tune ResNet-18 for animal classification.')
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--patience', type=int, default=12)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--image-size', type=int, default=224)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--backbone-lr', type=float, default=1e-4)
    parser.add_argument('--head-lr', type=float, default=8e-4)
    parser.add_argument('--val-ratio', type=float, default=0.2)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--no-pretrained', action='store_true')
    return parser.parse_args()


if __name__ == '__main__':
    main(parse_args())
