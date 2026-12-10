# Компьютерное зрение и глубокое обучение (CV & DL)

Репозиторий с лабораторными работами по курсам **Computer Vision** и **Deep Learning** (Обухов Арсений).  
Работы охватывают основные задачи компьютерного зрения и нейросетевого моделирования: классификацию изображений с нуля, бинарную семантическую сегментацию, детекцию объектов и instance-сегментацию.

---

## Сводная таблица работ

| Курс | Работа | Задача | Модель / Подход | Объём данных | Метрика | Материалы |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| **CV** | **Lab 01** | Классификация изображений (`5` классов, `32×32`) | `SimpleCNN` с нуля (4×`Conv+BN`, `Dropout`) | `4 870` train / `2 424` test | Accuracy | [README](computer_vision/01_CV_image_classification/CV_Lab_01_README.md) · [Colab](computer_vision/01_CV_image_classification/CV_01_colab.ipynb) · [train_cnn.py](computer_vision/01_CV_image_classification/cv-classification-1-simple-model/train_cnn.py) |
| **CV** | **Lab 02** | Классификация животных (`14` видов) | `SimpleCNN` (`128×128`, 3×`Conv`) | `1 248` train / `417` test | Accuracy (`>50%`) | [README](computer_vision/02_CV_classification/CV_Lab_02_README.md) · [Colab](computer_vision/02_CV_classification/CV_02_colab.ipynb) · [train_cnn.py](computer_vision/02_CV_classification/cv2%20classification%20animal/train_cnn.py) |
| **CV** | **Lab 03** | Бинарная сегментация питомцев | `UNet` с нуля / `UnetPlusPlus` (`EfficientNet-B1`) | `5 918` train / `400` test | F1 (Dice) | [README](computer_vision/03_CV_image_segmentation/CV_Lab_03_README.md) · [Colab](computer_vision/03_CV_image_segmentation/CV_03_colab.ipynb) · [train_unet.py](computer_vision/03_CV_image_segmentation/cv-3_task/train_unet.py) |
| **CV** | **Lab 04** | Детекция кратеров + RLE-маски | `YOLOv8n` / `Faster R-CNN` (`MobileNetV3`) | `98` train / `26` val / `35` test | F1 (Dice) | [README](computer_vision/04_CV_crater_detection/CV_Lab_04_README.md) · [Colab](computer_vision/04_CV_crater_detection/CV_04_colab.ipynb) · [train_yolo.py](computer_vision/04_CV_crater_detection/cv4%20detection%20craters/train_yolo.py) |
| **DL** | **Lab 01** | Классификация животных (`10` классов) | `AnimalCNN` (`128×128`, 3×`Conv`) | `17 559` train / `4 390` test | Accuracy | [README](deep_learning/01_DL_animal_classification/DL_Lab_01_README.md) · [Colab](deep_learning/01_DL_animal_classification/DL_01_colab.ipynb) · [train_cnn.py](deep_learning/01_DL_animal_classification/dl1_animals/train_cnn.py) |
| **DL** | **Lab 02** | Классификация русскоязычных текстов | FCNN / 1D-CNN / LSTM / GRU с нуля | Датасет по выбору | Accuracy / F1 | [README](deep_learning/02_DL_data_classification%20/DL_Lab_02_README.md) *(описание задания)* |
| **DL** | **Lab 03** | Instance-сегментация горной породы (`stone`) | `YOLOv8n-seg` + конвертация COCO $\rightarrow$ YOLO | `554` train / `27` test | mAP@[0.50:0.95] | [README](deep_learning/03_DL_rock_segmentation/DL_Lab_03_README.md) · [Colab](deep_learning/03_DL_rock_segmentation/DL_03_colab.ipynb) · [train_yolo_seg.py](deep_learning/03_DL_rock_segmentation/cv5_task/train_yolo_seg.py) |
| **Курс** | **WS 5** | Классификация `CIFAR-10` | `LeNet` в PyTorch | `50 000` train / `10 000` test | Accuracy | [WS5_SUBMIT.ipynb](course/WS5_SUBMIT.ipynb) |
| **Курс** | **WS 6** | Улучшение архитектур CNN (`CIFAR-10`) | Модифицированный `LeNet` (Residual, Depthwise, GAP) + `ResNet18` | `50 000` train / `10 000` test | Accuracy | [WS6_SUBMIT.ipynb](course/WS6_SUBMIT.ipynb) |
| **Курс** | **WS 7** | Transfer Learning и сравнение моделей | `ResNet18` (заморозка/разморозка), `NewResNet`, `timm` | `hymenoptera` / `CIFAR-10` | Accuracy | [WS7_SUBMIT.ipynb](course/WS7_SUBMIT.ipynb) |
| **Курс** | **WS 8** | Сегментация `Oxford-IIIT Pet` | `UNet` с нуля + `smp.Unet` (`EfficientNet-B0`) | `Oxford-IIIT Pet` + `test50` | Dice | [WS8_SUBMIT.ipynb](course/WS8_SUBMIT.ipynb) |
| **Курс** | **WS 10** | Детекция объектов (`Balloon`) | `YOLOv5s` (`ultralytics/yolov5`) | `Balloon` (`74` изображения) | mAP | [WS10_SUBMIT.ipynb](course/WS10_SUBMIT.ipynb) |

---

## Обзор выполненных работ

### Раздел 1. Computer Vision (`computer_vision/`)

1. **[CV Lab 01 — Классификация изображений с нуля](computer_vision/01_CV_image_classification/CV_Lab_01_README.md)**
   - **Задача:** классификация картинок `32×32` по 5 классам (`airplane`, `automobile`, `bird`, `cat`, `deer`) без предобученных моделей.
   - **Решение:** [`train_cnn.py`](computer_vision/01_CV_image_classification/cv-classification-1-simple-model/train_cnn.py) — собственная `SimpleCNN` (4 свёрточных блока с `BatchNorm2d` и `MaxPool2d`, `Dropout(0.25)`), нормализация к `[-1, 1]`, стратифицированное разбиение `85/15`, `Adam(lr=1e-3, weight_decay=1e-4)`, `15` эпох, сохранение лучших весов (`cnn_model.pth`) и экспорт предсказаний в `submission.csv` (готовая посылка — [`_yandex_submit_cv1.csv`](computer_vision/01_CV_image_classification/_yandex_submit_cv1.csv)).

2. **[CV Lab 02 — Классификация животных по видам](computer_vision/02_CV_classification/CV_Lab_02_README.md)**
   - **Задача:** распознавание `14` видов животных по разноразмерным `.jpg`-фотографиям.
   - **Решение:** [`train_cnn.py`](computer_vision/02_CV_classification/cv2%20classification%20animal/train_cnn.py) (ресайз к `128×128`, нормализация ImageNet, 3 свёрточных блока + классификатор, `15` эпох, экспорт `FILE_NAME,TARGET` для `test_new/`) и ноутбук [`cv-classification2.ipynb`](computer_vision/02_CV_classification/cv2%20classification%20animal/cv-classification2.ipynb) с `CustomDataset` для чтения класса из префикса имени файла и визуализацией батча.

3. **[CV Lab 03 — Бинарная сегментация питомцев](computer_vision/03_CV_image_segmentation/CV_Lab_03_README.md)**
   - **Задача:** попиксельное выделение силуэта кошек и собак (`F1 / Dice`).
   - **Решение:**
     - [`train_unet.py`](computer_vision/03_CV_image_segmentation/cv-3_task/train_unet.py) — классический `UNet` (энкодер/декодер из `DoubleConv` со skip-connections и `ConvTranspose2d`), обучение с `BCEWithLogitsLoss` (`10` эпох, `batch_size=8`), сохранение бинарных масок в `predictions/`.
     - [`cv3-template-prepare-predict.ipynb`](computer_vision/03_CV_image_segmentation/cv-3_task/cv3-template-prepare-predict.ipynb) — пайплайн с `Albumentations`, `smp.UnetPlusPlus(efficientnet-b1)`, `DiceLoss`, расчётом `IoU` и RLE-кодированием для `submission.csv`.

4. **[CV Lab 04 — Детекция кратеров на снимках](computer_vision/04_CV_crater_detection/CV_Lab_04_README.md)**
   - **Задача:** обнаружение кратеров на аэро- и спутниковых снимках с переводом в RLE-маски.
   - **Решение:**
     - [`train_yolo.py`](computer_vision/04_CV_crater_detection/cv4%20detection%20craters/train_yolo.py) — дообучение `YOLOv8n` (`100` эпох, `imgsz=640`, `batch=8`) с автогенерацией `crater_data.yaml`.
     - [`rcnn-detected.ipynb`](computer_vision/04_CV_crater_detection/cv4%20detection%20craters/rcnn-detected.ipynb) — детектор `Faster R-CNN` (`fasterrcnn_mobilenet_v3_large_fpn`), оценка качества, визуализация рамок и формирование `submission.csv` в формате RLE.

---

### Раздел 2. Deep Learning (`deep_learning/`)

1. **[DL Lab 01 — Классификация животных (10 классов)](deep_learning/01_DL_animal_classification/DL_Lab_01_README.md)**
   - **Задача:** классификация крупного датасета изображений животных (`17 559` обучающих и `4 390` тестовых снимков) по маппингу из [`label_map.csv`](deep_learning/01_DL_animal_classification/dl1_animals/label_map.csv).
   - **Решение:** [`train_cnn.py`](deep_learning/01_DL_animal_classification/dl1_animals/train_cnn.py) — `AnimalCNN` (3 свёрточных блока + полносвязный классификатор с `Dropout(0.3)`), `15` эпох, сохранение лучших весов по `val_acc` (`animal_model.pth`) и предсказаний для `test/`.

2. **[DL Lab 02 — Классификация русскоязычных текстов](deep_learning/02_DL_data_classification%20/DL_Lab_02_README.md)**
   - **Задача:** классификация текстов на русском языке при помощи архитектур `FCNN`, `1D-CNN`, `LSTM` или `GRU`, обученных с нуля (без предобученных трансформеров/LLM).
   - **Статус:** в директории зафиксированы постановка задачи и ограничения; реализация в процессе.

3. **[DL Lab 03 — Instance-сегментация фрагментов горной породы](deep_learning/03_DL_rock_segmentation/DL_Lab_03_README.md)**
   - **Задача:** поиск и поконтурное выделение каждого фрагмента породы (`stone`) на снимках карьеров, взрывных работ и конвейеров (`mAP@[0.50:0.95]`).
   - **Решение:**
     - [`train_yolo_seg.py`](deep_learning/03_DL_rock_segmentation/cv5_task/train_yolo_seg.py) — дообучение `YOLOv8n-seg` (`50` эпох, `imgsz=640`, `batch=8`) с генерацией `rock_segment.yaml`.
     - [`pipeline_yolo_seg.ipynb`](deep_learning/03_DL_rock_segmentation/cv5_task/pipeline_yolo_seg.ipynb) — анализ COCO-аннотаций (`train.json`), конвертация полигонов COCO $\rightarrow$ формат `YOLOv8-seg`, обучение, инференс на `test_score/` и визуализация предсказаний.

---

## Структура репозитория

```text
cv-dl/
├── README.md
├── gdrive_utils.py
├── course/
│   ├── WS5_SUBMIT.ipynb
│   ├── WS6_SUBMIT.ipynb
│   ├── WS7_SUBMIT.ipynb
│   ├── WS8_SUBMIT.ipynb
│   └── WS10_SUBMIT.ipynb
├── computer_vision/
│   ├── 01_CV_image_classification/
│   │   ├── CV_Lab_01_README.md
│   │   ├── _yandex_submit_cv1.csv
│   │   └── cv-classification-1-simple-model/
│   │       ├── train_cnn.py
│   │       ├── train.csv
│   │       ├── train/
│   │       └── test/
│   ├── 02_CV_classification/
│   │   ├── CV_Lab_02_README.md
│   │   └── cv2 classification animal/
│   │       ├── train_cnn.py
│   │       ├── cv-classification2.ipynb
│   │       ├── train/
│   │       └── test_new/
│   ├── 03_CV_image_segmentation/
│   │   ├── CV_Lab_03_README.md
│   │   └── cv-3_task/
│   │       ├── train_unet.py
│   │       ├── cv3-template-prepare-predict.ipynb
│   │       ├── train/ (images/, masks/)
│   │       └── test_64/ (images/)
│   └── 04_CV_crater_detection/
│       ├── CV_Lab_04_README.md
│       └── cv4 detection craters/
│           ├── train_yolo.py
│           ├── rcnn-detected.ipynb
│           ├── train/ (images/, labels/)
│           ├── valid/ (images/, labels/)
│           └── test/ (images/)
└── deep_learning/
    ├── 01_DL_animal_classification/
    │   ├── DL_Lab_01_README.md
    │   └── dl1_animals/
    │       ├── train_cnn.py
    │       ├── label_map.csv
    │       ├── train/
    │       └── test/
    ├── 02_DL_data_classification /
    │   └── DL_Lab_02_README.md
    └── 03_DL_rock_segmentation/
        ├── DL_Lab_03_README.md
        └── cv5_task/
            ├── train_yolo_seg.py
            ├── pipeline_yolo_seg.ipynb
            ├── train.json (Git LFS)
            ├── train/
            └── test_score/
```

---

## Автосохранение результатов на Google Диск

Все 6 обучающих скриптов после завершения обучения и инференса автоматически копируют результаты в отдельную подпапку лабораторной работы через общий модуль [`gdrive_utils.py`](gdrive_utils.py):

- **В Google Colab:** при необходимости автоматически монтируется `/content/drive` и файлы сохраняются в `/content/drive/MyDrive/cv-dl-results/<лаба>/`.
- **Локально (Google Drive Desktop):** ищется папка синхронизации (`My Drive` / `Мой диск`) и результаты складываются в `cv-dl-results/<лаба>/`.
- **Явный путь (`GDRIVE_DIR`):** можно задать произвольную папку через переменную окружения, например:

  ```bash
  export GDRIVE_DIR="$HOME/GoogleDriveBackup"
  ```

Сохраняются все итоговые артефакты: веса моделей (`cnn_model.pth`, `cnn_animal_model.pth`, `unet_model.pth`, `animal_model.pth`), файлы `submission.csv`, папка масок `predictions/`, а для YOLO-работ — конфиг `.yaml` и вся папка `runs/` с чекпоинтами и графиками. Если Google Диск не подключён, скрипт выводит предупреждение и не прерывает работу.

---

## Используемый стек

- **Язык:** Python 3.12
- **Глубокое обучение и CV:** `PyTorch`, `Torchvision`, `Ultralytics (YOLOv8)`, `segmentation-models-pytorch`, `Albumentations`, `OpenCV`, `Pillow`
- **Анализ данных и визуализация:** `NumPy`, `Pandas`, `scikit-learn`, `Matplotlib`, `PyYAML`, `tqdm`

---

## Быстрый старт

1. Клонируйте репозиторий и при необходимости подтяните крупные файлы через Git LFS (для `train.json` в DL Lab 03):

   ```bash
   git clone https://github.com/scennen/cv-dl.git
   cd cv-dl
   git lfs pull
   ```

2. Установите зависимости:

   ```bash
   pip install torch torchvision ultralytics segmentation-models-pytorch albumentations opencv-python pillow numpy pandas scikit-learn matplotlib pyyaml tqdm
   ```

3. Запустите нужную лабораторную работу из её директории, например:

   ```bash
   # CV Lab 01: классификация 5 классов с нуля
   python computer_vision/01_CV_image_classification/cv-classification-1-simple-model/train_cnn.py

   # CV Lab 03: сегментация U-Net
   python computer_vision/03_CV_image_segmentation/cv-3_task/train_unet.py

   # DL Lab 01: классификация 10 классов животных
   python deep_learning/01_DL_animal_classification/dl1_animals/train_cnn.py
   ```
