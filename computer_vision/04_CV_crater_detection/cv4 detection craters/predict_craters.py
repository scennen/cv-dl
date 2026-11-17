"""CV Lab 4: предсказания на тесте -> submission_cv4.csv (RLE).

Маска строится заполнением предсказанных bbox (класс 0 — кратер),
RLE column-major (Kaggle-стиль), как в ноутбуке-шаблоне.

Запуск после обучения:
    python predict_craters.py [--conf 0.2] [--run crater_detection]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
TEST_IMAGES = ROOT / 'test' / 'images'


def rle_encode(mask: np.ndarray) -> str:
    """Column-major RLE; пустая маска -> '' (см. шаблон ноутбука)."""
    pixels = mask.T.flatten()
    pixels = np.concatenate([[0], pixels.astype(np.uint8), [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return ' '.join(str(int(x)) for x in runs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', default='crater_detection',
                        help='имя эксперимента в папке runs')
    parser.add_argument('--conf', type=float, default=0.2,
                        help='порог уверенности детекции')
    parser.add_argument('--out', default='submission_cv4.csv')
    args = parser.parse_args()

    weights = ROOT / 'runs' / args.run / 'weights' / 'best.pt'
    if not weights.exists():
        raise FileNotFoundError(
            f'Нет весов: {weights}. Сначала обучите модель (train_yolo.py).')

    model = YOLO(str(weights))
    results = model.predict(source=str(TEST_IMAGES), conf=args.conf,
                            iou=0.6, imgsz=640, stream=True)

    rows = []
    for res in results:
        h, w = res.orig_shape
        mask = np.zeros((h, w), dtype=np.uint8)
        if res.boxes is not None and len(res.boxes) > 0:
            for box in res.boxes.xyxy.cpu().numpy():
                x1, y1, x2, y2 = box
                mask[max(0, int(y1)):min(h, int(y2)),
                     max(0, int(x1)):min(w, int(x2))] = 1
        rows.append({'FILE_NAME': Path(res.path).name,
                     'TARGET': rle_encode(mask)})

    df = pd.DataFrame(rows).sort_values('FILE_NAME')
    df.to_csv(ROOT / args.out, index=False)
    print(f'Saved {len(df)} rows to {args.out}')

    save_artifacts_to_drive(files=[ROOT / args.out],
                            dirs=[weights.parent])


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


if __name__ == '__main__':
    main()
