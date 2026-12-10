# Детекция кратеров на снимках поверхности с помощью YOLOv8 (ultralytics)

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image

# ищем gdrive_utils.py в родительских папках, чтобы скрипт работал при любой глубине вложенности
for parent in Path(__file__).resolve().parents:
    if (parent / 'gdrive_utils.py').exists():
        if str(parent) not in sys.path:
            sys.path.append(str(parent))
        break
from gdrive_utils import save_results_to_gdrive

# папка скрипта и путь к конфигу датасета для YOLO
ROOT = Path(__file__).resolve().parent
DATA_YAML = ROOT / 'crater_data.yaml'
SUBMISSION_CSV = ROOT / 'submission.csv'


def write_data_yaml():
    # формируем yaml-файл с путями к train/valid и одним классом crater
    data = {
        'train': str((ROOT / 'train' / 'images').as_posix()),
        'val': str((ROOT / 'valid' / 'images').as_posix()),
        'nc': 1,
        'names': {'0': 'crater'},
    }
    DATA_YAML.write_text(yaml.safe_dump(
        data, sort_keys=False), encoding='utf-8')
    print(f'Wrote {DATA_YAML}')


def rle_encode(mask_np):
    # кодируем бинарную маску в RLE (column-major, индексация с 1)
    pixels = mask_np.T.flatten()
    pixels = np.concatenate([[0], pixels, [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return ' '.join(str(x) for x in runs)


def predict_test(best_model: Path):
    # предсказываем рамки кратеров на test/images и переводим в RLE-маски для submission.csv
    from ultralytics import YOLO

    test_images = ROOT / 'test' / 'images'
    if not best_model.exists() or not test_images.exists():
        return

    model = YOLO(str(best_model))
    results = model.predict(
        source=str(test_images),
        imgsz=640,
        conf=0.25,
        save=True,
        project=str(ROOT / 'runs'),
        name='crater_predict',
        exist_ok=True,
    )

    rows = []
    for res in results:
        img_path = Path(res.path)
        w, h = Image.open(img_path).size
        mask = np.zeros((h, w), dtype=np.uint8)
        if res.boxes is not None and len(res.boxes) > 0:
            for box in res.boxes.xyxy.cpu().numpy():
                x1, y1, x2, y2 = np.clip(box.astype(int), [0, 0, 0, 0], [w, h, w, h])
                mask[y1:y2, x1:x2] = 1
        rows.append({'FILE_NAME': img_path.name, 'TARGET': rle_encode(mask)})

    pd.DataFrame(rows).sort_values('FILE_NAME').to_csv(SUBMISSION_CSV, index=False)
    print(f'Saved predictions to {SUBMISSION_CSV} ({len(rows)} rows)')


def main():
    write_data_yaml()

    from ultralytics import YOLO

    # берем легкую предобученную модель yolov8n и дообучаем на кратерах
    model = YOLO('yolov8n.pt')
    model.train(
        data=str(DATA_YAML),
        epochs=100,
        imgsz=640,
        batch=8,
        project=str(ROOT / 'runs'),
        name='crater_detection',
        exist_ok=True,
    )

    # лучшие веса автоматически сохраняются в runs/crater_detection/weights/best.pt
    best_model = ROOT / 'runs' / 'crater_detection' / 'weights' / 'best.pt'
    print(f'Best model: {best_model}')

    predict_test(best_model)

    # копируем конфиг, всю папку runs (веса, графики, предсказания) и submission.csv на Google Диск
    save_results_to_gdrive(
        'CV_04_crater_detection',
        [DATA_YAML, ROOT / 'runs', SUBMISSION_CSV],
    )


if __name__ == '__main__':
    main()
