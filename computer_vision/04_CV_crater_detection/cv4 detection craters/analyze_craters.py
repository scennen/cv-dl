"""CV Lab 4: обязательный анализ результатов (по заданию — 15 баллов).

Скрипт выполняет на ВАЛИДАЦИИ (есть YOLO-разметка) все три пункта задания:

a) анализ по размеру объектов (Small / Medium / Large, пороги COCO
   по площади bbox в пикселях: <32^2, 32^2..96^2, >96^2);
b) зависимость Dice от порога уверенности (график);
c) визуализация успешных и ошибочных предсказаний с пояснениями.

Запуск после обучения:
    python analyze_craters.py [--run crater_detection]

Результаты: analysis/ (графики, csv, картинки).
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
VALID_IMAGES = ROOT / 'valid' / 'images'
VALID_LABELS = ROOT / 'valid' / 'labels'
OUT_DIR = ROOT / 'analysis'
OUT_DIR.mkdir(exist_ok=True)

SMALL_AREA = 32 ** 2      # COCO: area < 32^2
LARGE_AREA = 96 ** 2      # COCO: area > 96^2


def yolo_txt_to_boxes(txt_path: Path, img_w: int, img_h: int):
    """YOLO bbox (class cx cy w h, норм.) -> [(x1,y1,x2,y2), ...]."""
    boxes = []
    if txt_path.exists() and txt_path.stat().st_size > 0:
        for line in txt_path.read_text().splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            cx, cy, bw, bh = map(float, parts[1:5])
            x1 = (cx - bw / 2) * img_w
            y1 = (cy - bh / 2) * img_h
            x2 = (cx + bw / 2) * img_w
            y2 = (cy + bh / 2) * img_h
            boxes.append((x1, y1, x2, y2))
    return boxes


def boxes_to_mask(boxes, h, w):
    mask = np.zeros((h, w), dtype=np.uint8)
    for x1, y1, x2, y2 in boxes:
        mask[max(0, int(y1)):min(h, int(y2)),
             max(0, int(x1)):min(w, int(x2))] = 1
    return mask


def dice(a, b):
    inter = np.logical_and(a, b).sum()
    denom = a.sum() + b.sum()
    if denom == 0:
        return 1.0
    return 2.0 * inter / denom


def bucket(area):
    if area < SMALL_AREA:
        return 'small'
    if area <= LARGE_AREA:
        return 'medium'
    return 'large'


def match_boxes(pred_boxes, gt_boxes, iou_thr=0.5):
    """Жадное сопоставление предсказаний с GT по IoU.

    Возвращает (tp, fp, fn, список пар (gt_box, pred_box)).
    """
    pairs = []
    used_pred = set()
    tp = 0
    for g in gt_boxes:
        best_iou, best_j = 0.0, -1
        for j, p in enumerate(pred_boxes):
            if j in used_pred:
                continue
            xx1 = max(g[0], p[0]); yy1 = max(g[1], p[1])
            xx2 = min(g[2], p[2]); yy2 = min(g[3], p[3])
            inter = max(0, xx2 - xx1) * max(0, yy2 - yy1)
            union = ((g[2]-g[0])*(g[3]-g[1]) + (p[2]-p[0])*(p[3]-p[1]) - inter)
            iou = inter / union if union > 0 else 0.0
            if iou > best_iou:
                best_iou, best_j = iou, j
        if best_iou >= iou_thr and best_j >= 0:
            used_pred.add(best_j)
            tp += 1
            pairs.append((g, pred_boxes[best_j]))
    fp = len(pred_boxes) - tp
    fn = len(gt_boxes) - tp
    return tp, fp, fn, pairs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', default='crater_detection')
    parser.add_argument('--conf', type=float, default=0.2)
    args = parser.parse_args()

    weights = ROOT / 'runs' / args.run / 'weights' / 'best.pt'
    if not weights.exists():
        raise FileNotFoundError(f'Нет весов: {weights}')
    model = YOLO(str(weights))

    img_paths = sorted(VALID_IMAGES.glob('*'))
    results = model.predict(source=[str(p) for p in img_paths],
                            conf=args.conf, iou=0.6, imgsz=640,
                            stream=True, verbose=False)

    # ---------- пункт (a): анализ по размеру ----------
    bucket_stats = {b: {'iou': [], 'gt': 0, 'pred_matched': 0}
                    for b in ('small', 'medium', 'large')}
    image_dices = []

    vis_records = []   # (dice, имя файла) для пункта (c)

    for res in results:
        fname = Path(res.path).name
        h, w = res.orig_shape
        stem = Path(fname).stem
        txt = VALID_LABELS / f'{stem}.txt'

        gt_boxes = yolo_txt_to_boxes(txt, w, h)
        pred_boxes = res.boxes.xyxy.cpu().numpy().tolist() \
            if res.boxes is not None else []

        pred_mask = boxes_to_mask(pred_boxes, h, w)
        gt_mask = boxes_to_mask(gt_boxes, h, w)
        d = dice(pred_mask, gt_mask)
        image_dices.append({'FILE_NAME': fname, 'dice': d})
        vis_records.append((d, fname, res, gt_boxes, pred_boxes, h, w))

        tp, fp, fn, pairs = match_boxes(pred_boxes, gt_boxes)
        for g, p in pairs:
            b = bucket((g[2]-g[0]) * (g[3]-g[1]))
            bucket_stats[b]['gt'] += 1
            bucket_stats[b]['pred_matched'] += 1
            xx1 = max(g[0], p[0]); yy1 = max(g[1], p[1])
            xx2 = min(g[2], p[2]); yy2 = min(g[3], p[3])
            inter = max(0, xx2-xx1) * max(0, yy2-yy1)
            union = ((g[2]-g[0])*(g[3]-g[1]) + (p[2]-p[0])*(p[3]-p[1]) - inter)
            iou = inter / union if union > 0 else 0.0
            bucket_stats[b]['iou'].append(iou)
        for g in gt_boxes[len(pairs):]:
            b = bucket((g[2]-g[0]) * (g[3]-g[1]))
            bucket_stats[b]['gt'] += 1

    df_dice = pd.DataFrame(image_dices)
    df_dice.to_csv(OUT_DIR / 'valid_dice_per_image.csv', index=False)

    rows = []
    for b, s in bucket_stats.items():
        rows.append({
            'bucket': b,
            'gt_objects': s['gt'],
            'matched': s['pred_matched'],
            'recall': s['pred_matched'] / s['gt'] if s['gt'] else np.nan,
            'mean_iou_matched': float(np.mean(s['iou'])) if s['iou'] else np.nan,
        })
    df_size = pd.DataFrame(rows)
    df_size.to_csv(OUT_DIR / 'analysis_by_size.csv', index=False)
    print('\n=== (a) Анализ по размеру объектов (COCO small/medium/large) ===')
    print(df_size.to_string(index=False))

    # ---------- пункт (b): Dice vs порог уверенности ----------
    thresholds = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    mean_dices = []
    for t in thresholds:
        results_t = model.predict(source=[str(p) for p in img_paths],
                                  conf=t, iou=0.6, imgsz=640,
                                  stream=True, verbose=False)
        dices = []
        for res in results_t:
            h, w = res.orig_shape
            stem = Path(res.path).stem
            gt_boxes = yolo_txt_to_boxes(VALID_LABELS / f'{stem}.txt', w, h)
            pred_boxes = res.boxes.xyxy.cpu().numpy().tolist() \
                if res.boxes is not None else []
            dices.append(dice(boxes_to_mask(pred_boxes, h, w),
                              boxes_to_mask(gt_boxes, h, w)))
        mean_dices.append(float(np.mean(dices)))
        print(f'conf={t:.2f} -> mean_dice={mean_dices[-1]:.4f}')

    plt.figure(figsize=(8, 5))
    plt.plot(thresholds, mean_dices, marker='o')
    plt.xlabel('Confidence threshold')
    plt.ylabel('Mean Dice (valid)')
    plt.title('Dice vs confidence threshold')
    plt.grid(True)
    plt.savefig(OUT_DIR / 'dice_vs_threshold.png', dpi=150,
                bbox_inches='tight')
    plt.close()
    pd.DataFrame({'conf': thresholds, 'mean_dice': mean_dices}).to_csv(
        OUT_DIR / 'dice_vs_threshold.csv', index=False)
    print('\n=== (b) График Dice от порога сохранён: analysis/dice_vs_threshold.png ===')

    # ---------- пункт (c): визуализация лучших/худших ----------
    vis_records.sort(key=lambda r: r[0], reverse=True)
    best_n, worst_n = 3, 3
    cases = ([('success', r) for r in vis_records[:best_n]] +
             [('error', r) for r in vis_records[-worst_n:]])

    import cv2

    for case, (d, fname, res, gt_boxes, pred_boxes, h, w) in cases:
        img = res.orig_img.copy()
        for g in gt_boxes:
            x1, y1, x2, y2 = map(int, g)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)   # GT: красный
        for p in pred_boxes:
            x1, y1, x2, y2 = map(int, p)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)   # pred: зелёный
        tag = 'best' if case == 'success' else 'worst'
        out = OUT_DIR / f'{tag}_dice{d:.3f}_{fname}'
        cv2.imwrite(str(out), img)
        print(f'[{case}] {fname} dice={d:.3f} -> {out.name}')

    print('\nПояснения к типичным ошибкам (для отчёта):')
    print('- пропущенные мелкие кратеры: маленький масштаб после ресайза;')
    print('- ложные срабатывания: кратероподобные текстуры (тени, кольца);')
    print('- неточная маска/box: заполненный bbox грубее сегментационной маски.')

    print('\nВсе артефакты анализа в папке analysis/')

    # Бэкап результатов анализа на Google Drive (Colab)
    import shutil
    drive_root = Path('/content/drive/MyDrive')
    if drive_root.is_dir():
        dest = drive_root / 'cv-dl' / ROOT.name / 'analysis'
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(OUT_DIR, dest)
        print(f'Saved to Drive: {dest}')
    else:
        print('Google Drive не подключён — артефакты остались локально.')


if __name__ == '__main__':
    main()
