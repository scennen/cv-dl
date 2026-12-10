# Instance-сегментация фрагментов горной породы (класс stone) с помощью YOLOv8-seg

import csv
import json
import math
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import yaml

# ищем gdrive_utils.py в родительских папках, чтобы скрипт работал при любой глубине вложенности
for parent in Path(__file__).resolve().parents:
    if (parent / 'gdrive_utils.py').exists():
        if str(parent) not in sys.path:
            sys.path.append(str(parent))
        break
from gdrive_utils import save_results_to_gdrive

# папка скрипта и пути к данным/конфигу/посылке
ROOT = Path(__file__).resolve().parent
TRAIN_JSON = ROOT / 'train.json'
TRAIN_IMG_DIR = ROOT / 'train'
TEST_IMG_DIR = ROOT / 'test_score'
DATASET_DIR = ROOT / 'dataset'
DATA_YAML = ROOT / 'rock_segment.yaml'
SUBMISSION_CSV = ROOT / 'submission.csv'


def prepare_yolo_dataset(val_ratio: float = 0.15, seed: int = 42):
    # конвертируем COCO-аннотации из train.json в формат YOLOv8-seg (train/val split)
    if not TRAIN_JSON.exists():
        raise FileNotFoundError(f'Не найден файл разметки: {TRAIN_JSON}')

    # проверяем, что train.json это настоящий JSON, а не Git LFS указатель
    first_line = TRAIN_JSON.open('r', encoding='utf-8').readline()
    if first_line.startswith('version https://git-lfs.github.com'):
        raise RuntimeError('train.json является указателем Git LFS — выполните git lfs pull')

    if (DATASET_DIR / 'train' / 'labels').exists() and any((DATASET_DIR / 'train' / 'labels').glob('*.txt')):
        print('Датасет YOLO уже сконвертирован, пропускаем конвертацию')
        return

    with open(TRAIN_JSON, 'r', encoding='utf-8') as f:
        coco = json.load(f)

    # группируем полигоны по image_id
    anns_by_img = {}
    for ann in coco['annotations']:
        anns_by_img.setdefault(ann['image_id'], []).append(ann)

    images = [img for img in coco['images'] if (TRAIN_IMG_DIR / img['file_name']).exists()]
    rng = random.Random(seed)
    rng.shuffle(images)

    n_val = max(1, int(len(images) * val_ratio))
    splits = {
        'val': images[:n_val],
        'train': images[n_val:],
    }

    for split_name, split_images in splits.items():
        img_out = DATASET_DIR / split_name / 'images'
        lbl_out = DATASET_DIR / split_name / 'labels'
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        for info in split_images:
            fname = info['file_name']
            w, h = info['width'], info['height']
            src = TRAIN_IMG_DIR / fname
            shutil.copyfile(src, img_out / fname)

            lines = []
            for ann in anns_by_img.get(info['id'], []):
                for polygon in ann.get('segmentation', []):
                    if not isinstance(polygon, list) or len(polygon) < 6:
                        continue
                    coords = []
                    for i in range(0, len(polygon), 2):
                        nx = min(1.0, max(0.0, polygon[i] / w))
                        ny = min(1.0, max(0.0, polygon[i + 1] / h))
                        coords.append(f'{nx:.6f} {ny:.6f}')
                    lines.append('0 ' + ' '.join(coords))

            (lbl_out / f'{Path(fname).stem}.txt').write_text('\n'.join(lines), encoding='utf-8')

    print(f'Сконвертировано: train={len(splits["train"])}, val={len(splits["val"])}')


def write_data_yaml():
    # создаем yaml с путями к сконвертированному датасету и классом stone
    data = {
        'path': str(DATASET_DIR.as_posix()),
        'train': 'train/images',
        'val': 'val/images',
        'nc': 1,
        'names': {'0': 'stone'},
    }
    DATA_YAML.write_text(yaml.safe_dump(
        data, sort_keys=False), encoding='utf-8')
    print(f'Wrote {DATA_YAML}')


def _simplify_and_close(points, max_points: int = 60):
    # прореживаем полигон и замыкаем контур (первая точка == последняя)
    if len(points) > max_points:
        step = math.ceil(len(points) / max_points)
        points = points[::step]
    pts = list(points)
    if len(pts) > 0 and (pts[-1][0] != pts[0][0] or pts[-1][1] != pts[0][1]):
        pts.append(pts[0])
    return pts


def predict_test(best_model: Path):
    # предсказываем полигоны камней на test_score и формируем submission.csv
    from ultralytics import YOLO

    if not best_model.exists() or not TEST_IMG_DIR.exists():
        return

    model = YOLO(str(best_model))
    results = model.predict(
        source=str(TEST_IMG_DIR),
        imgsz=640,
        conf=0.4,
        iou=0.6,
        max_det=1000,
        save=True,
        project=str(ROOT / 'runs'),
        name='segmentation_predict',
        exist_ok=True,
    )

    rows = [['FILE_NAME', 'CONFIDENCE', 'TARGET']]
    for res in results:
        fname = Path(res.path).name
        if res.masks is None or res.masks.xy is None:
            continue
        h, w = res.orig_shape[0], res.orig_shape[1]
        confs = res.boxes.conf
        for i, mask_xy in enumerate(res.masks.xy):
            poly = _simplify_and_close(np.asarray(mask_xy, dtype=float))
            if len(poly) < 3:
                continue
            coords = []
            for px, py in poly:
                nx = min(1.0, max(0.0, px / w))
                ny = min(1.0, max(0.0, py / h))
                coords.append(f'{nx:.6f} {ny:.6f}')
            rows.append([fname, f'{float(confs[i]):.4f}', '0 ' + ' '.join(coords)])

    with open(SUBMISSION_CSV, 'w', newline='', encoding='utf-8') as f:
        csv.writer(f).writerows(rows)
    print(f'Saved predictions to {SUBMISSION_CSV} ({len(rows) - 1} objects)')


def main():
    prepare_yolo_dataset()
    write_data_yaml()

    from ultralytics import YOLO

    # загружаем предобученную сегментационную модель yolov8n-seg и дообучаем 50 эпох
    model = YOLO('yolov8n-seg.pt')
    model.train(
        data=str(DATA_YAML),
        epochs=50,
        imgsz=640,
        batch=8,
        project=str(ROOT / 'runs'),
        name='segmentation',
        exist_ok=True,
    )

    # путь к лучшим весам, которые сохранит ultralytics
    best_model = ROOT / 'runs' / 'segmentation' / 'weights' / 'best.pt'
    print(f'Best model: {best_model}')

    predict_test(best_model)

    # копируем конфиг, всю папку runs (веса, графики, предсказания) и submission.csv на Google Диск
    save_results_to_gdrive(
        'DL_03_rock_segmentation',
        [DATA_YAML, ROOT / 'runs', SUBMISSION_CSV],
    )


if __name__ == '__main__':
    main()
