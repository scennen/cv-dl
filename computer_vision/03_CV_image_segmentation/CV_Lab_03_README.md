# CV Lab 03 — Бинарная сегментация изображений (U-Net / U-Net++)

## Цель работы

Построить модель бинарной семантической сегментации для выделения питомцев (собак и кошек) на изображениях, обучить её на тренировочном наборе и сформировать предсказания масок для тестовых снимков.

---

## Данные

- **Ссылка на набор данных:** [Яндекс Диск](https://disk.yandex.ru/d/wO9uzXkfvibt9A)
- **Обучающая выборка:**
  - `cv-3_task/train/images/` — `5 918` исходных изображений
  - `cv-3_task/train/masks/` — `5 918` соответствующих масок
- **Тестовая выборка:** `cv-3_task/test_64/images/` — `400` изображений

---

## Метрика качества

Для оценки используется **F1 (Dice)** по попиксельному совпадению бинарных масок, усреднённый по всем изображениям:

$$F1 = \frac{2 \cdot |GT \cap Pred|}{|GT| + |Pred|}$$

- Если `GT` и `Pred` оба пустые $\rightarrow$ `F1 = 1.0`.
- Итоговые баллы: `F1 × 100` (от `0` до `100`).
- **Порог по условию:** необходимо набрать минимум `F1 > 0.88`, а в отчёте показать примеры прогнозов модели.

---

## Реализация

В директории находятся два подхода к решению задачи:

1. [`train_unet.py`](cv-3_task/train_unet.py) — самостоятельная **U-Net** с обучением и validation-пайплайном:
   - Корректно преобразует Oxford-IIIT Pet trimap (`1=питомец`, `2=граница`, `3=фон`) в foreground-маску. Старый порог по нормализованным grayscale-значениям превращал все классы `1/2/3` в нули, и модель училась предсказывать пустой фон.
   - Пять уровней U-Net, синхронные flip/rotation аугментации для изображения и маски, размер `256×256`.
   - Комбинация BCE + soft Dice, `AdamW`, scheduler по validation Dice, подбор порога бинаризации на validation и early stopping (до `60` эпох).
   - Лучшие веса `unet_model.pth`, выбранный порог `best_threshold.txt`, TTA и маски/RLE для `test_64/images/`.
2. [`cv3-template-prepare-predict.ipynb`](cv-3_task/cv3-template-prepare-predict.ipynb) — вариант с transfer learning `smp.UnetPlusPlus(efficientnet-b1)`:
   - Та же корректная бинаризация (`mask == 1`), spatial/color аугментации и согласованный размер train/validation.
   - Dice+BCE, меньший learning rate для ImageNet encoder, validation IoU, сохранение лучшего checkpoint и early stopping.
   - RLE-кодирование с проверкой round-trip (`encode ↔ decode`) и экспорт в `submission.csv`.

---

## Формат посылки (RLE)

CSV-файл `submission.csv` с заголовком и двумя колонками:

```csv
FILE_NAME,TARGET
yorkshire_terrier_173.jpg,748 6 809 9 868 15 ...
japanese_chin_14.jpg,1499 5 1560 15 ...
```

- `FILE_NAME` — имя файла изображения из тестового набора
- `TARGET` — RLE-кодирование бинарной маски (column-major, 1-индексация)

---

## Запуск

```bash
cd computer_vision/03_CV_image_segmentation/cv-3_task
python train_unet.py
```
