from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
DATA_YAML = ROOT / 'crater_data.yaml'


def write_data_yaml():
    data = {
        'train': str((ROOT / 'train').as_posix()),
        'val': str((ROOT / 'valid').as_posix()),
        'nc': 1,
        'names': {'0': 'crater'},
    }
    DATA_YAML.write_text(yaml.safe_dump(
        data, sort_keys=False), encoding='utf-8')
    print(f'Wrote {DATA_YAML}')


def main():
    write_data_yaml()

    from ultralytics import YOLO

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

    best_model = ROOT / 'runs' / 'crater_detection' / 'weights' / 'best.pt'
    print(f'Best model: {best_model}')


if __name__ == '__main__':
    main()
