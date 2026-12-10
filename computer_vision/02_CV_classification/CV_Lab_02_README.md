# CV Lab 02 — Классификация животных по видам (14 классов)

## Цель работы

Обучить свёрточную нейронную сеть для многоклассовой классификации изображений животных по видам и сформировать предсказания для тестового набора.

- **Метрика оценки:** `Accuracy` (доля правильных ответов; целевой порог по условию — выше `50%`).

---

## Данные

- **Формат изображений:** `.jpg` произвольного разрешения.
- **Обучающая выборка (`cv2 classification animal/train/`):** `1 248` изображений по `14` классам (`bear`, `bird`, `cat`, `deer`, `dog`, `dolphin`, `elephant`, `giraffe`, `horse`, `kangaroo`, `lion`, `panda`, `tiger`, `zebra`), класс закодирован в имени файла (`<class>_<id>.jpg`).
- **Тестовая выборка (`cv2 classification animal/test_new/`):** `417` изображений без разметки.

---

## Реализация

В директории представлены два файла:

1. [`train_cnn.py`](cv2%20classification%20animal/train_cnn.py) — скрипт обучения и инференса на PyTorch:
   - **Препроцессинг:** приведение изображений к размеру `128×128`, перевод в тензор и нормализация со статистиками ImageNet (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).
   - **Разбиение данных:** стратифицированный split `85% / 15%` на `train` и `val` (`random_state=42`).
   - **Архитектура `SimpleCNN`:** 3 свёрточных блока (`Conv2d(3→32→64→128, kernel_size=3, padding=1)` + `ReLU` + `MaxPool2d(2)`) и полносвязная голова (`Flatten` → `Linear(128×16×16, 256)` → `ReLU` → `Dropout(0.3)` → `Linear(256, num_classes)`).
   - **Обучение:** `CrossEntropyLoss`, `Adam(lr=1e-3)`, `batch_size=32`, `15` эпох, автоматический выбор GPU/CPU, сохранение весов в `cnn_animal_model.pth` и предсказаний для `test_new/` в `submission.csv` (с автовыгрузкой на Google Диск).
   - *Примечание:* текущая реализация `build_dataset_rows()` в скрипте ориентирована на структуру `train/<class_name>/*.jpg`, тогда как в выгруженной папке `train/` файлы лежат плоско с префиксом класса в имени.
2. [`cv-classification2.ipynb`](cv2%20classification%20animal/cv-classification2.ipynb) — исследовательский ноутбук для работы с плоской структурой данных:
   - Класс `CustomDataset`, читающий маппинг `class_names.csv` и извлекающий метку класса из префикса имени файла (`file_name.split("_")[0]`).
   - Сборка `DataLoader` и визуализация батча с денормализацией (`imshow`).

---

## Формат итогового файла

CSV-файл `submission.csv` с заголовком и двумя столбцами (`FILE_NAME`, `TARGET` — индекс класса от `0` до `13` согласно `class_names.csv`):

```csv
FILE_NAME,TARGET
f1.jpg,1
f2.jpg,2
f3.jpg,0
f4.jpg,1
f5.jpg,13
f6.jpg,0
```

---

## Запуск

```bash
cd "computer_vision/02_CV_classification/cv2 classification animal"
python train_cnn.py
```
