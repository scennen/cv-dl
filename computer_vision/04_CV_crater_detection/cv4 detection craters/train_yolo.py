"""CV Lab 4: детекция кратеров (YOLOv8).

Запуск одного эксперимента:
    python train_yolo.py

Режим серии экспериментов (для таблицы результатов по заданию):
    python train_yolo.py --sweep

Результаты серии пишутся в experiments.csv (val mAP50 / mAP50-95).
"""
import argparse
import csv
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
DATA_YAML = ROOT / 'crater_data.yaml'
EXPERIMENTS_CSV = ROOT / 'experiments.csv'


def write_data_yaml():
    data = {
        'train': str((ROOT / 'train' / 'images').as_posix()),
        'val': str((ROOT / 'valid' / 'images').as_posix()),
        'nc': 1,
        'names': {0: 'crater'},
    }
    DATA_YAML.write_text(yaml.safe_dump(data, sort_keys=False),
                         encoding='utf-8')
    print(f'Wrote {DATA_YAML}')


def run_experiment(ultralytics, name, model_name, epochs, batch, imgsz, lr0):
    """Обучает один вариант и возвращает метрики на valid."""
    model = ultralytics.YOLO(model_name)
    model.train(
        data=str(DATA_YAML),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        lr0=lr0,
        project=str(ROOT / 'runs'),
        name=name,
        exist_ok=True,
    )

    metrics = model.val()
    result = {
        'name': name,
        'model': model_name,
        'epochs': epochs,
        'batch': batch,
        'imgsz': imgsz,
        'lr0': lr0,
        'map50': float(metrics.box.map50),
        'map50_95': float(metrics.box.map),
    }
    print(result)
    return result


def append_row(row):
    header = ['name', 'model', 'epochs', 'batch', 'imgsz', 'lr0',
              'map50', 'map50_95']
    new_file = not EXPERIMENTS_CSV.exists()
    with open(EXPERIMENTS_CSV, 'a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=header)
        if new_file:
            writer.writeheader()
        writer.writerow(row)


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


def sweep():
    """Минимум 3 эксперимента с разными гиперпараметрами (по заданию)."""
    from ultralytics import YOLO  # noqa: F401 (импорт проверяет установку)
    import ultralytics

    configs = [
        # name, model, epochs, batch, imgsz, lr0
        dict(name='exp1_n100_lr001', model_name='yolov8n.pt',
             epochs=100, batch=16, imgsz=640, lr0=0.01),
        dict(name='exp2_n100_lr0005', model_name='yolov8n.pt',
             epochs=100, batch=16, imgsz=640, lr0=0.005),
        dict(name='exp3_s150_lr001', model_name='yolov8s.pt',
             epochs=150, batch=16, imgsz=640, lr0=0.01),
    ]
    rows = []
    for cfg in configs:
        rows.append(run_experiment(ultralytics, **cfg))
        append_row(rows[-1])
        # Сохраняем веса каждого эксперимента сразу — сессия может оборваться
        save_artifacts_to_drive(
            files=[EXPERIMENTS_CSV],
            dirs=[ROOT / 'runs' / cfg['name']])
    print('\n=== Сводка экспериментов ===')
    for r in rows:
        print(r)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sweep', action='store_true',
                        help='запустить серию из 3+ экспериментов')
    args = parser.parse_args()

    write_data_yaml()

    if args.sweep:
        sweep()
        return

    import ultralytics
    result = run_experiment(
        ultralytics,
        name='crater_detection',
        model_name='yolov8n.pt',
        epochs=100,
        batch=16,
        imgsz=640,
        lr0=0.01,
    )
    append_row(result)
    save_artifacts_to_drive(
        files=[EXPERIMENTS_CSV],
        dirs=[ROOT / 'runs' / 'crater_detection'])
    print(f"Best model: {ROOT / 'runs' / 'crater_detection' /
          'weights' / 'best.pt'}")


if __name__ == '__main__':
    main()
