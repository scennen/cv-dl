# Fine-tune YOLO for small, approximately circular crater detections.

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image, ImageDraw

for parent in Path(__file__).resolve().parents:
    if (parent / 'gdrive_utils.py').exists():
        if str(parent) not in sys.path:
            sys.path.append(str(parent))
        break
from gdrive_utils import save_results_to_gdrive

ROOT = Path(__file__).resolve().parent
DATA_YAML = ROOT / 'crater_data.yaml'
SUBMISSION_CSV = ROOT / 'submission.csv'
TRAIN_IMAGES = ROOT / 'train' / 'images'
VALID_IMAGES = ROOT / 'valid' / 'images'
TEST_IMAGES = ROOT / 'test' / 'images'


def write_data_yaml():
    if not TRAIN_IMAGES.is_dir() or not VALID_IMAGES.is_dir():
        raise FileNotFoundError(
            f'Expected YOLO image directories: {TRAIN_IMAGES} and {VALID_IMAGES}'
        )
    data = {
        'train': str(TRAIN_IMAGES.resolve()),
        'val': str(VALID_IMAGES.resolve()),
        'nc': 1,
        'names': ['crater'],
    }
    DATA_YAML.write_text(yaml.safe_dump(data, sort_keys=False), encoding='utf-8')
    print(f'Wrote {DATA_YAML}')


def rle_encode(mask_np):
    pixels = mask_np.T.reshape(-1).astype(np.uint8)
    pixels = np.concatenate(([0], pixels, [0]))
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return ' '.join(str(value) for value in runs)


def predict_test(best_model: Path, args):
    from ultralytics import YOLO

    if not best_model.is_file():
        raise FileNotFoundError(f'Best YOLO checkpoint not found: {best_model}')
    if not TEST_IMAGES.is_dir():
        raise FileNotFoundError(f'Test image directory not found: {TEST_IMAGES}')

    model = YOLO(str(best_model))
    results = model.predict(
        source=str(TEST_IMAGES),
        imgsz=args.imgsz,
        conf=args.conf,
        iou=0.55,
        max_det=300,
        save=True,
        project=str(ROOT / 'runs'),
        name='crater_predict',
        exist_ok=True,
        augment=True,
        verbose=False,
    )

    rows = []
    for result in results:
        image_path = Path(result.path)
        with Image.open(image_path) as image_file:
            width, height = image_file.size
        # Detection annotations only provide boxes. Craters are approximately
        # circular, so an ellipse is a less biased mask approximation than the
        # old filled rectangle (which marked every box corner as foreground).
        mask_image = Image.new('L', (width, height), 0)
        draw = ImageDraw.Draw(mask_image)
        if result.boxes is not None and len(result.boxes) > 0:
            boxes = result.boxes.xyxy.cpu().numpy()
            for x1, y1, x2, y2 in boxes:
                left = int(np.clip(np.floor(x1), 0, width - 1))
                top = int(np.clip(np.floor(y1), 0, height - 1))
                right = int(np.clip(np.ceil(x2), left + 1, width))
                bottom = int(np.clip(np.ceil(y2), top + 1, height))
                draw.ellipse((left, top, right, bottom), fill=1)
        mask = np.asarray(mask_image, dtype=np.uint8)
        rows.append({'FILE_NAME': image_path.name, 'TARGET': rle_encode(mask)})

    pd.DataFrame(rows, columns=['FILE_NAME', 'TARGET']).sort_values(
        'FILE_NAME'
    ).to_csv(SUBMISSION_CSV, index=False)
    print(f'Saved {len(rows)} predictions to {SUBMISSION_CSV}')


def train(args):
    from ultralytics import YOLO

    write_data_yaml()
    model = YOLO(args.model)
    model.train(
        data=str(DATA_YAML),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch_size,
        device=args.device,
        workers=args.workers,
        seed=args.seed,
        patience=args.patience,
        optimizer='AdamW',
        lr0=0.001,
        lrf=0.01,
        cos_lr=True,
        close_mosaic=15,
        # Craters have no preferred orientation; rotation and flips increase
        # the effective size of this very small training set.
        degrees=180.0,
        translate=0.08,
        scale=0.35,
        fliplr=0.5,
        flipud=0.5,
        hsv_h=0.01,
        hsv_s=0.35,
        hsv_v=0.3,
        mosaic=0.6,
        mixup=0.0,
        project=str(ROOT / 'runs'),
        name='crater_detection',
        exist_ok=True,
        plots=True,
        save=True,
        verbose=True,
    )

    best_model = ROOT / 'runs' / 'crater_detection' / 'weights' / 'best.pt'
    print(f'Best model: {best_model}')
    predict_test(best_model, args)
    save_results_to_gdrive(
        'CV_04_crater_detection',
        [DATA_YAML, ROOT / 'runs', SUBMISSION_CSV],
    )


def parse_args():
    parser = argparse.ArgumentParser(description='Train YOLO on the crater dataset.')
    parser.add_argument('--model', default='yolov8s.pt')
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--patience', type=int, default=40)
    parser.add_argument('--imgsz', type=int, default=960)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--device', default=None, help='CUDA device (e.g. 0) or cpu')
    parser.add_argument('--conf', type=float, default=0.15)
    parser.add_argument('--seed', type=int, default=42)
    return parser.parse_args()


if __name__ == '__main__':
    train(parse_args())
