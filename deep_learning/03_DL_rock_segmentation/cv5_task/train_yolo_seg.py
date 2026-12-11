# Fine-tune YOLOv8-seg for instance segmentation of rock fragments.

import argparse
import csv
import json
import math
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import yaml

for parent in Path(__file__).resolve().parents:
    if (parent / 'gdrive_utils.py').exists():
        if str(parent) not in sys.path:
            sys.path.append(str(parent))
        break
from gdrive_utils import save_results_to_gdrive

ROOT = Path(__file__).resolve().parent
TRAIN_JSON = ROOT / 'train.json'
TRAIN_IMG_DIR = ROOT / 'train'
TEST_IMG_DIR = ROOT / 'test_score'
DATASET_DIR = ROOT / 'dataset'
DATA_YAML = ROOT / 'rock_segment.yaml'
SUBMISSION_CSV = ROOT / 'submission.csv'


def _split_is_ready(split: str) -> bool:
    image_dir = DATASET_DIR / split / 'images'
    label_dir = DATASET_DIR / split / 'labels'
    images = list(image_dir.glob('*')) if image_dir.is_dir() else []
    labels = list(label_dir.glob('*.txt')) if label_dir.is_dir() else []
    # Empty label files are valid for images with no visible objects.
    return bool(images) and len(images) == len(labels)


def prepare_yolo_dataset(val_ratio: float = 0.15, seed: int = 42):
    if not TRAIN_JSON.exists():
        raise FileNotFoundError(f'Не найден файл разметки: {TRAIN_JSON}')
    with TRAIN_JSON.open('rb') as file:
        prefix = file.read(128)
    if prefix.startswith(b'version https://git-lfs.github.com'):
        raise RuntimeError('train.json является указателем Git LFS — выполните git lfs pull')

    if _split_is_ready('train') and _split_is_ready('val'):
        print('YOLO train/val уже подготовлены, пропускаем конвертацию')
        return

    with TRAIN_JSON.open('r', encoding='utf-8') as file:
        coco = json.load(file)

    annotations_by_image = {}
    for annotation in coco.get('annotations', []):
        annotations_by_image.setdefault(annotation['image_id'], []).append(annotation)

    images = [
        image for image in coco.get('images', [])
        if (TRAIN_IMG_DIR / image['file_name']).is_file()
    ]
    if len(images) < 2:
        raise RuntimeError(f'Need at least two annotated images; found {len(images)}')

    rng = random.Random(seed)
    rng.shuffle(images)
    n_val = min(len(images) - 1, max(1, round(len(images) * val_ratio)))
    splits = {'val': images[:n_val], 'train': images[n_val:]}

    # Clear stale generated folders only; source images/JSON are never touched.
    for split_name in splits:
        split_dir = DATASET_DIR / split_name
        if split_dir.exists():
            shutil.rmtree(split_dir)

    for split_name, split_images in splits.items():
        image_out = DATASET_DIR / split_name / 'images'
        label_out = DATASET_DIR / split_name / 'labels'
        image_out.mkdir(parents=True, exist_ok=True)
        label_out.mkdir(parents=True, exist_ok=True)

        for info in split_images:
            filename = info['file_name']
            width = int(info['width'])
            height = int(info['height'])
            if width <= 0 or height <= 0:
                raise ValueError(f'Invalid image dimensions for {filename}: {width}x{height}')
            shutil.copyfile(TRAIN_IMG_DIR / filename, image_out / filename)

            lines = []
            for annotation in annotations_by_image.get(info['id'], []):
                segmentation = annotation.get('segmentation', [])
                # COCO polygon annotations are a list of flat [x0,y0,...] arrays.
                # RLE-style dict segmentations require pycocotools and cannot be
                # represented directly by YOLO's polygon labels.
                if not isinstance(segmentation, list):
                    continue
                for polygon in segmentation:
                    if not isinstance(polygon, list) or len(polygon) < 6 or len(polygon) % 2:
                        continue
                    coords = []
                    for index in range(0, len(polygon), 2):
                        x = min(1.0, max(0.0, float(polygon[index]) / width))
                        y = min(1.0, max(0.0, float(polygon[index + 1]) / height))
                        coords.extend((x, y))
                    # Drop degenerate contours after clipping.
                    if len(coords) >= 6 and len(set(zip(coords[::2], coords[1::2]))) >= 3:
                        point_text = ' '.join(f'{value:.6f}' for value in coords)
                        lines.append('0 ' + point_text)

            (label_out / f'{Path(filename).stem}.txt').write_text(
                '\n'.join(lines), encoding='utf-8'
            )

    print(f'Сконвертировано: train={len(splits["train"])}, val={len(splits["val"])}')


def write_data_yaml():
    if not _split_is_ready('train') or not _split_is_ready('val'):
        raise RuntimeError('YOLO train/val folders are incomplete; prepare the dataset first')
    data = {
        'path': str(DATASET_DIR.resolve().as_posix()),
        'train': 'train/images',
        'val': 'val/images',
        'nc': 1,
        'names': ['stone'],
    }
    DATA_YAML.write_text(yaml.safe_dump(data, sort_keys=False), encoding='utf-8')
    print(f'Wrote {DATA_YAML}')


def _simplify_polygon(points, max_points: int = 100):
    points = np.asarray(points, dtype=float)
    if len(points) > max_points:
        step = math.ceil(len(points) / max_points)
        points = points[::step]
    # YOLO labels do not need a repeated last==first vertex.
    if len(points) > 1 and np.allclose(points[0], points[-1]):
        points = points[:-1]
    return points


def predict_test(best_model: Path, args):
    from ultralytics import YOLO

    if not best_model.is_file():
        raise FileNotFoundError(f'Best YOLO checkpoint not found: {best_model}')
    if not TEST_IMG_DIR.is_dir():
        raise FileNotFoundError(f'Test image directory not found: {TEST_IMG_DIR}')

    model = YOLO(str(best_model))
    results = model.predict(
        source=str(TEST_IMG_DIR),
        imgsz=args.imgsz,
        conf=args.conf,
        iou=0.6,
        max_det=1000,
        save=True,
        project=str(ROOT / 'runs'),
        name='segmentation_predict',
        exist_ok=True,
        augment=True,
        verbose=False,
    )

    rows = [['FILE_NAME', 'CONFIDENCE', 'TARGET']]
    for result in results:
        filename = Path(result.path).name
        if result.masks is None or result.masks.xy is None:
            continue
        height, width = result.orig_shape
        confidences = result.boxes.conf
        for index, polygon_xy in enumerate(result.masks.xy):
            polygon = _simplify_polygon(polygon_xy)
            if len(polygon) < 3:
                continue
            coords = []
            for x, y in polygon:
                coords.extend((
                    f'{min(1.0, max(0.0, x / width)):.6f}',
                    f'{min(1.0, max(0.0, y / height)):.6f}',
                ))
            rows.append([
                filename,
                f'{float(confidences[index]):.4f}',
                '0 ' + ' '.join(coords),
            ])

    with SUBMISSION_CSV.open('w', newline='', encoding='utf-8') as file:
        csv.writer(file).writerows(rows)
    print(f'Saved predictions to {SUBMISSION_CSV} ({len(rows) - 1} objects)')


def train(args):
    from ultralytics import YOLO

    prepare_yolo_dataset(val_ratio=args.val_ratio, seed=args.seed)
    write_data_yaml()
    model = YOLO(args.model)
    model.train(
        data=str(DATA_YAML),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch_size,
        workers=args.workers,
        device=args.device,
        seed=args.seed,
        patience=args.patience,
        optimizer='AdamW',
        lr0=0.001,
        lrf=0.01,
        cos_lr=True,
        close_mosaic=15,
        # Moderate, task-appropriate augmentation for the small rock dataset.
        hsv_h=0.01,
        hsv_s=0.45,
        hsv_v=0.35,
        degrees=12.0,
        translate=0.08,
        scale=0.4,
        fliplr=0.5,
        flipud=0.5,
        mosaic=0.7,
        mixup=0.0,
        copy_paste=0.1,
        project=str(ROOT / 'runs'),
        name='segmentation',
        exist_ok=True,
        save=True,
        save_period=10,
        plots=True,
        verbose=True,
    )

    best_model = ROOT / 'runs' / 'segmentation' / 'weights' / 'best.pt'
    print(f'Best model: {best_model}')
    predict_test(best_model, args)
    save_results_to_gdrive(
        'DL_03_rock_segmentation',
        [DATA_YAML, ROOT / 'runs', SUBMISSION_CSV],
    )


def parse_args():
    parser = argparse.ArgumentParser(description='Train YOLOv8-seg on the rock dataset.')
    parser.add_argument('--model', default='yolov8s-seg.pt')
    parser.add_argument('--epochs', type=int, default=180)
    parser.add_argument('--patience', type=int, default=35)
    parser.add_argument('--imgsz', type=int, default=960)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--device', default=None, help='CUDA device (e.g. 0) or cpu')
    parser.add_argument('--conf', type=float, default=0.15)
    parser.add_argument('--val-ratio', type=float, default=0.15)
    parser.add_argument('--seed', type=int, default=42)
    return parser.parse_args()


if __name__ == '__main__':
    train(parse_args())
