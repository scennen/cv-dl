"""DL Lab 3 (cv5): сегментация камней — YOLOv8-seg.

Полный корректный пайплайн:
  1. Конвертация COCO (train.json) -> YOLO-формат со сплитом train/val
     (val нужна, чтобы выбрать best.pt по честной метрике, а не по train).
  2. Обучение yolov8m-seg.
  3. Предсказание на test_score и сборка submission_cv5.csv
     (FILE_NAME,CONFIDENCE,TARGET; полигон нормализован, контур замкнут).

Запуск: python train_yolo_seg.py [--epochs 100] [--conf 0.25]
"""
import argparse
import csv
import json
import math
import random
import shutil
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
TRAIN_JSON = ROOT / 'train.json'
TRAIN_IMG_DIR = ROOT / 'train'
TEST_DIR = ROOT / 'test_score'
DATASET_DIR = ROOT / 'dataset'
DATA_YAML = ROOT / 'rock_segment.yaml'
OUTPUT_CSV = ROOT / 'submission_cv5.csv'

SEED = 42
VAL_FRACTION = 0.1


def convert_and_split():
    """COCO -> YOLO: dataset/train/images+labels, dataset/val/images+labels."""
    with open(TRAIN_JSON, encoding='utf-8') as f:
        coco = json.load(f)

    images = {img['id']: img for img in coco['images']}
    anns_by_img = {}
    for ann in coco['annotations']:
        anns_by_img.setdefault(ann['image_id'], []).append(ann)

    img_ids = sorted(images.keys())
    rng = random.Random(SEED)
    rng.shuffle(img_ids)
    n_val = int(len(img_ids) * VAL_FRACTION)
    val_ids = set(img_ids[:n_val])

    converted = 0
    for img_id, info in images.items():
        split = 'val' if img_id in val_ids else 'train'
        fname = info['file_name']
        w, h = info['width'], info['height']

        img_out = DATASET_DIR / split / 'images'
        lbl_out = DATASET_DIR / split / 'labels'
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        src = TRAIN_IMG_DIR / fname
        if not src.exists():
            print(f'[SKIP] {fname} не найден')
            continue
        shutil.copy2(src, img_out / fname)

        lines = []
        for ann in anns_by_img.get(img_id, []):
            for polygon in ann['segmentation']:
                if len(polygon) < 6:
                    continue
                coords = []
                for i in range(0, len(polygon), 2):
                    nx = min(1.0, max(0.0, polygon[i] / w))
                    ny = min(1.0, max(0.0, polygon[i + 1] / h))
                    coords.append(f'{nx:.6f}')
                    coords.append(f'{ny:.6f}')
                lines.append('0 ' + ' '.join(coords))
        (lbl_out / (Path(fname).stem + '.txt')).write_text(
            '\n'.join(lines), encoding='utf-8')
        converted += 1

    print(f'Конвертировано: {converted} (val: {len(val_ids)})')


def write_data_yaml():
    data = {
        'path': str(DATASET_DIR.as_posix()),
        'train': 'train/images',
        'val': 'val/images',
        'nc': 1,
        'names': {0: 'stone'},
    }
    DATA_YAML.write_text(yaml.safe_dump(data, sort_keys=False),
                         encoding='utf-8')
    print(f'Wrote {DATA_YAML}')


def train(epochs):
    from ultralytics import YOLO

    model = YOLO('yolov8m-seg.pt')     # m даёт заметно лучше n на этом датасете
    model.train(
        data=str(DATA_YAML),
        epochs=epochs,
        imgsz=960,          # камни мелкие — крупный вход помогает
        batch=8,
        optimizer='auto',
        project=str(ROOT / 'runs'),
        name='segmentation',
        exist_ok=True,
    )
    return ROOT / 'runs' / 'segmentation' / 'weights' / 'best.pt'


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


def keep_closed(points):
    """Замыкает контур: последняя точка = первая (как в примере README)."""
    if (points[-1][0], points[-1][1]) == (points[0][0], points[0][1]):
        return points
    return list(points) + [points[0]]


def simplify_contour(points, max_points=60):
    n = len(points)
    if n <= max_points:
        return points
    step = math.ceil(n / max_points)
    return points[::step]


def predict_and_submit(weights, conf):
    from ultralytics import YOLO

    model = YOLO(str(weights))
    results = model.predict(
        source=str(TEST_DIR),
        imgsz=960,
        conf=conf,          # для COCO mAP нужен НИЗКИЙ порог, 0.4 режет recall
        iou=0.6,
        max_det=1000,
        stream=True,
    )

    rows = [['FILE_NAME', 'CONFIDENCE', 'TARGET']]
    n_objects = 0
    for res in results:
        fname = Path(res.path).name
        if res.masks is None or res.masks.xy is None:
            continue
        w, h = res.orig_shape[1], res.orig_shape[0]
        confs = res.boxes.conf
        for i, mask_xy in enumerate(res.masks.xy):
            conf_i = float(confs[i])
            poly = simplify_contour(list(map(tuple, mask_xy)), 60)
            poly = keep_closed(poly)
            xy = []
            for px, py in poly:
                nx = min(1.0, max(0.0, px / w))
                ny = min(1.0, max(0.0, py / h))
                xy.append(f'{nx:.6f} {ny:.6f}')
            rows.append([fname, f'{conf_i:.4f}', '0 ' + ' '.join(xy)])
            n_objects += 1

    with open(OUTPUT_CSV, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerows(rows)
    print(f'Saved: {OUTPUT_CSV} (объектов: {n_objects})')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--conf', type=float, default=0.25)
    parser.add_argument('--skip-train', action='store_true',
                        help='только сабмит по уже обученным весам')
    args = parser.parse_args()

    convert_and_split()
    write_data_yaml()

    if args.skip_train:
        weights = ROOT / 'runs' / 'segmentation' / 'weights' / 'best.pt'
        if not weights.exists():
            raise FileNotFoundError(f'Нет весов: {weights}')
    else:
        weights = train(args.epochs)
        print(f'Best model: {weights}')

    predict_and_submit(weights, args.conf)
    save_artifacts_to_drive(
        files=[OUTPUT_CSV],
        dirs=[weights.parent])


if __name__ == '__main__':
    main()
