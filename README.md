# CV-DL Labs

Учебные лабораторные работы по компьютерному зрению (CV1–CV4) и глубокому обучению (DL1–DL3). Все решения исправлены и подготовлены к обучению в Google Colab.

## Структура

| Лаба | Задача | Решение | Colab-ноутбук |
|---|---|---|---|
| CV1 | Классификация картинок 32×32, 5 классов | `train_cnn.py` | `cv1_image_classification_colab.ipynb` |
| CV2 | Классификация животных, 14 классов | `train_cnn.py` | `cv2_animal_classification_colab.ipynb` |
| CV3 | Сегментация питомцев (RLE) | `train_unet.py` | `cv3_pet_segmentation_colab.ipynb` |
| CV4 | Детекция кратеров (YOLOv8) + анализ | `train_yolo.py`, `predict_craters.py`, `analyze_craters.py` | `cv4_crater_detection_colab.ipynb` |
| DL1 | Классификация животных, 10 классов | `train_cnn.py` | `dl1_animal_classification_colab.ipynb` |
| DL2 | Классификация русского текста (Lenta.ru) | `solution_text_classification.py` | — (скрипт сам качает датасет) |
| DL3 | Сегментация камней (YOLOv8-seg) | `train_yolo_seg.py` | `dl3_rock_segmentation_colab.ipynb` |

Ноутбуки лежат рядом со скриптами внутри папок соответствующих лаб.

## Обучение в Google Colab (основной способ)

### Шаг 1. Подготовка (один раз)

1. Заархивируй папку лабы **целиком, вместе с данными** в zip:

   | Лаба | Папка | Имя zip |
   |---|---|---|
   | CV1 | `computer_vision/01_CV_image_classification/cv-classification-1-simple-model` | `cv1.zip` |
   | CV2 | `computer_vision/02_CV_classification/cv2 classification animal` | `cv2.zip` |
   | CV3 | `computer_vision/03_CV_image_segmentation/cv-3_task` | `cv3.zip` |
   | CV4 | `computer_vision/04_CV_crater_detection/cv4 detection craters` | `cv4.zip` |
   | DL1 | `deep_learning/01_DL_animal_classification/dl1_animals` | `dl1.zip` |
   | DL3 | `deep_learning/03_DL_rock_segmentation/cv5_task` | `dl3.zip` |

2. Залей zip-архивы на свой **Google Drive** в папку `MyDrive/cv-dl/` (создай её).
3. Открой ноутбук лабы в [Colab](https://colab.research.google.com) («Загрузить ноутбук» или с Drive).

### Шаг 2. Запуск

1. В Colab выбери: **Среда выполнения → Сменить среду выполнения → GPU (T4)**.
2. Запусти ячейки **сверху вниз** (Shift+Enter). Ничего вручную вводить не нужно:
   - ноутбук подключит Google Drive (`drive.mount`);
   - распакует zip на локальный диск `/content` (быстро, не работать напрямую из Drive);
   - установит недостающие зависимости (`ultralytics` для CV4/DL3, остальное есть в Colab);
   - запустит обучение.
3. В конце последняя ячейка проверит наличие всех артефактов и напечатает `OK`.

### Шаг 3. Результаты

Каждый скрипт в конце **автоматически копирует артефакты на Google Drive** в `MyDrive/cv-dl/<имя папки лабы>/`:

- `submission*.csv` — файлы для сабмита;
- веса моделей (`.pth` / `best.pt`);
- для CV4: `experiments.csv` (таблица экспериментов) и `analysis/` (графики и таблицы анализа).

Если Drive не подключён (локальный запуск) — копирование просто пропускается, скрипт не падает.

### Время на GPU T4 (ориентировочно)

| Лаба | Время |
|---|---|
| CV1 | ~15–30 мин |
| CV2 | ~20–40 мин |
| CV3 | ~40–60 мин |
| CV4 (один прогон) | ~1–2 ч |
| CV4 (`--sweep`, 3 эксперимента) | ~4–6 ч |
| DL1 | ~1–2 ч |
| DL2 | ~30–60 мин |
| DL3 | ~1.5–3 ч |

### Если сессия Colab оборвалась

Ничего не потеряно: веса и CSV уже на Drive. Открой ноутбук заново и продолжи с нужной ячейки. CV4 дописывает строки в `experiments.csv` и бэкапит веса после каждого эксперимента — можно продолжать с места обрыва.

## Локальный запуск (альтернатива)

Нужны Python 3.10+, `torch`, `torchvision`, `pandas`, `scikit-learn`, `Pillow` (и `ultralytics`, `opencv-python` для CV4/DL3; `matplotlib` для CV4):

```bash
# CV1–CV3, DL1
python train_cnn.py          # или train_unet.py

# CV4: полный цикл
python train_yolo.py --sweep # 3 эксперимента -> experiments.csv
python predict_craters.py    # -> submission_cv4.csv
python analyze_craters.py    # -> analysis/ (пункты a/b/c задания)

# DL2 (датасет скачивается сам, ~1 ГБ)
python solution_text_classification.py

# DL3: конвертация COCO -> YOLO, сплит, обучение, сабмит
python train_yolo_seg.py
```

## Форматы сабмитов

- **CV1**: без заголовка, текстовые названия классов;
- **CV2**: `FILE_NAME,TARGET` (с заголовком, классы 0..13, маппинг — `class_names.csv`);
- **CV3, CV4**: `FILE_NAME,TARGET`, маска в RLE (column-major);
- **DL1**: `id,label`;
- **DL3**: `FILE_NAME,CONFIDENCE,TARGET`, нормализованный замкнутый полигон;
- **DL2**: сабмит-файла нет — качество оценивается по accuracy на test из вывода скрипта.

## CV4 — обязательный анализ (15 баллов)

`analyze_craters.py` выполняет все пункты задания на валидации:

- **(a)** разбор по размеру объектов (small/medium/large, пороги COCO) → `analysis/analysis_by_size.csv`;
- **(b)** зависимость Dice от порога уверенности → `analysis/dice_vs_threshold.png` + `.csv`;
- **(c)** визуализация лучших и худших предсказаний (зелёный — предсказание, красный — GT) → `analysis/best_*.png`, `worst_*.png`.
