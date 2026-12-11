# Компьютерное зрение и глубокое обучение (CV & DL)

Репозиторий с лабораторными работами по курсам **Computer Vision** и **Deep Learning** (Обухов Арсений).  
Работы охватывают основные задачи компьютерного зрения и нейросетевого моделирования: классификацию изображений с нуля, бинарную семантическую сегментацию, детекцию объектов и instance-сегментацию.

---

## Сводная таблица работ

| Курс | Работа | Задача | Модель / Подход | Объём данных | Метрика | Материалы |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| **CV** | **Lab 01** | Классификация изображений (`5` классов, `32×32`) | Residual CNN с нуля + crop/color augmentation | `4 870` unique train / `2 424` test | Accuracy | [README](computer_vision/01_CV_image_classification/CV_Lab_01_README.md) · [Colab](computer_vision/01_CV_image_classification/CV_01_colab.ipynb) · [train_cnn.py](computer_vision/01_CV_image_classification/cv-classification-1-simple-model/train_cnn.py) |
| **CV** | **Lab 02** | Классификация животных (`14` видов) | Fine-tuned `ResNet18` + class balancing/TTA | `1 248` train / `417` test | Accuracy (`>50%`) | [README](computer_vision/02_CV_classification/CV_Lab_02_README.md) · [Colab](computer_vision/02_CV_classification/CV_02_colab.ipynb) · [train_cnn.py](computer_vision/02_CV_classification/cv02_animal_classification/train_cnn.py) |
| **CV** | **Lab 03** | Бинарная сегментация питомцев | U-Net + Dice/BCE, threshold tuning, early stopping | `5 918` train / `400` test | F1 (Dice) | [README](computer_vision/03_CV_image_segmentation/CV_Lab_03_README.md) · [Colab](computer_vision/03_CV_image_segmentation/CV_03_colab.ipynb) · [train_unet.py](computer_vision/03_CV_image_segmentation/cv-3_task/train_unet.py) |
| **CV** | **Lab 04** | Детекция кратеров + RLE-маски | Fine-tuned `YOLOv8s` (`960px`) + ellipse masks | `98` train / `26` val / `35` test | F1 (Dice) | [README](computer_vision/04_CV_crater_detection/CV_Lab_04_README.md) · [Colab](computer_vision/04_CV_crater_detection/CV_04_colab.ipynb) · [train_yolo.py](computer_vision/04_CV_crater_detection/cv04_crater_detection/train_yolo.py) |
| **DL** | **Lab 01** | Классификация животных (`10` классов) | Fine-tuned `ResNet50` + balanced sampling/TTA | `17 559` train / `4 390` test | Accuracy | [README](deep_learning/01_DL_animal_classification/DL_Lab_01_README.md) · [Colab](deep_learning/01_DL_animal_classification/DL_01_colab.ipynb) · [train_cnn.py](deep_learning/01_DL_animal_classification/dl1_animals/train_cnn.py) |
| **DL** | **Lab 02** | Классификация русскоязычных текстов | FCNN / 1D-CNN / LSTM / GRU с нуля | Датасет по выбору | Accuracy / F1 | [README](deep_learning/02_DL_data_classification/DL_Lab_02_README.md) *(описание задания)* |
| **DL** | **Lab 03** | Instance-сегментация горной породы (`stone`) | Fine-tuned `YOLOv8s-seg` (`960px`) + отдельный val split | `554` train / `27` test | mAP@[0.50:0.95] | [README](deep_learning/03_DL_rock_segmentation/DL_Lab_03_README.md) · [Colab](deep_learning/03_DL_rock_segmentation/DL_03_colab.ipynb) · [train_yolo_seg.py](deep_learning/03_DL_rock_segmentation/cv5_task/train_yolo_seg.py) |
| **Курс** | **WS 5** | Классификация `CIFAR-10` | `LeNet` в PyTorch | `50 000` train / `10 000` test | Accuracy | [WS5_SUBMIT.ipynb](course/WS5_SUBMIT.ipynb) |
| **Курс** | **WS 6** | Улучшение архитектур CNN (`CIFAR-10`) | Модифицированный `LeNet` (Residual, Depthwise, GAP) + `ResNet18` | `50 000` train / `10 000` test | Accuracy | [WS6_SUBMIT.ipynb](course/WS6_SUBMIT.ipynb) |
| **Курс** | **WS 7** | Transfer Learning и сравнение моделей | `ResNet18` (заморозка/разморозка), `NewResNet`, `timm` | `hymenoptera` / `CIFAR-10` | Accuracy | [WS7_SUBMIT.ipynb](course/WS7_SUBMIT.ipynb) |
| **Курс** | **WS 8** | Сегментация `Oxford-IIIT Pet` | `UNet` с нуля + `smp.Unet` (`EfficientNet-B0`) | `Oxford-IIIT Pet` + `test50` | Dice | [WS8_SUBMIT.ipynb](course/WS8_SUBMIT.ipynb) |
| **Курс** | **WS 10** | Детекция объектов (`Balloon`) | `YOLOv5s` (`ultralytics/yolov5`) | `Balloon` (`74` изображения) | mAP | [WS10_SUBMIT.ipynb](course/WS10_SUBMIT.ipynb) |

---

## Обзор выполненных работ

### Раздел 1. Computer Vision (`computer_vision/`)

1. **[CV Lab 01 — Классификация изображений с нуля](computer_vision/01_CV_image_classification/CV_Lab_01_README.md)**
   - **Задача:** классификация картинок `32×32` по 5 классам без предобученных моделей.
   - **Решение:** [`train_cnn.py`](computer_vision/01_CV_image_classification/cv-classification-1-simple-model/train_cnn.py) — residual CNN с crop/color augmentation, удалением повторных строк до split, `AdamW` + cosine schedule, до `120` эпох и early stopping; сохраняются лучшие веса и TTA-предсказания.

2. **[CV Lab 02 — Классификация животных по видам](computer_vision/02_CV_classification/CV_Lab_02_README.md)**
   - **Задача:** распознавание `14` видов животных по разноразмерным `.jpg`-фотографиям.
   - **Решение:** [`train_cnn.py`](computer_vision/02_CV_classification/cv02_animal_classification/train_cnn.py) — fine-tuned `ResNet18`, аугментации и class balancing, scheduler/early stopping, восстановление целевых ID из `class_names.csv`, TTA и экспорт `FILE_NAME,TARGET`.

3. **[CV Lab 03 — Бинарная сегментация питомцев](computer_vision/03_CV_image_segmentation/CV_Lab_03_README.md)**
   - **Задача:** попиксельное выделение силуэта кошек и собак (`F1 / Dice`).
   - **Решение:** [`train_unet.py`](computer_vision/03_CV_image_segmentation/cv-3_task/train_unet.py) — U-Net с исправленной бинаризацией Oxford trimap (`1=питомец`, `2=граница`, `3=фон`), синхронными аугментациями, Dice+BCE, validation Dice, подбором порога и early stopping.
   - Для notebook-варианта [`cv3-template-prepare-predict.ipynb`](computer_vision/03_CV_image_segmentation/cv-3_task/cv3-template-prepare-predict.ipynb) также исправлена бинаризация и добавлен завершённый цикл обучения `UnetPlusPlus`.

4. **[CV Lab 04 — Детекция кратеров на снимках](computer_vision/04_CV_crater_detection/CV_Lab_04_README.md)**
   - **Задача:** обнаружение кратеров на аэро- и спутниковых снимках с переводом в RLE-маски.
   - **Решение:** [`train_yolo.py`](computer_vision/04_CV_crater_detection/cv04_crater_detection/train_yolo.py) — pretrained `YOLOv8s`, повышенное разрешение, rotation/flip augmentations и early stopping; при экспорте bbox преобразуется в эллипс вместо заполненного прямоугольника.
   - [`rcnn-detected.ipynb`](computer_vision/04_CV_crater_detection/cv04_crater_detection/rcnn-detected.ipynb) содержит альтернативную реализацию Faster R-CNN.

---

### Раздел 2. Deep Learning (`deep_learning/`)

1. **[DL Lab 01 — Классификация животных (10 классов)](deep_learning/01_DL_animal_classification/DL_Lab_01_README.md)**
   - **Задача:** классификация датасета из `17 559` train и `4 390` test изображений по маппингу [`label_map.csv`](deep_learning/01_DL_animal_classification/dl1_animals/label_map.csv).
   - **Решение:** [`train_cnn.py`](deep_learning/01_DL_animal_classification/dl1_animals/train_cnn.py) — pretrained `ResNet50`, augmentation + mild class balancing, differential learning rates, validation/early stopping и horizontal-flip TTA.

2. **[DL Lab 02 — Классификация русскоязычных текстов](deep_learning/02_DL_data_classification/DL_Lab_02_README.md)**
   - **Задача:** классификация текстов на русском языке при помощи архитектур `FCNN`, `1D-CNN`, `LSTM` или `GRU`, обученных с нуля (без предобученных трансформеров/LLM).
   - **Статус:** в директории зафиксированы постановка задачи и ограничения; реализация в процессе.

3. **[DL Lab 03 — Instance-сегментация фрагментов горной породы](deep_learning/03_DL_rock_segmentation/DL_Lab_03_README.md)**
   - **Задача:** поиск и поконтурное выделение каждого фрагмента породы (`stone`) на снимках карьеров, взрывных работ и конвейеров (`mAP@[0.50:0.95]`).
   - **Решение:**
     - [`train_yolo_seg.py`](deep_learning/03_DL_rock_segmentation/cv5_task/train_yolo_seg.py) — дообучение `YOLOv8s-seg` (`180` эпох, `imgsz=960`, `batch=4`) с reproducible train/val split и early stopping.
     - [`pipeline_yolo_seg.ipynb`](deep_learning/03_DL_rock_segmentation/cv5_task/pipeline_yolo_seg.ipynb) — анализ COCO-аннотаций (`train.json`), конвертация полигонов COCO $\rightarrow$ формат `YOLOv8-seg`, обучение, инференс на `test_score/` и визуализация предсказаний.

---

## Структура репозитория

```text
cv-dl/
├── README.md
├── gdrive_utils.py
├── kaggle/
│   ├── README.md
│   └── Run_All_Training_Labs.ipynb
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
│   │   └── cv02_animal_classification/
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
│       └── cv04_crater_detection/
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
    ├── 02_DL_data_classification/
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

## Данные и Git LFS

Учебные данные хранятся рядом с соответствующими лабораторными, чтобы структура репозитория совпадала с путями, которые ожидают training-скрипты. Единственное исключение — `deep_learning/03_DL_rock_segmentation/cv5_task/train.json` (около 337 МБ): он хранится через Git LFS, потому что слишком велик для обычного Git-файла. Остальные файлы датасетов хранятся обычными объектами Git.

Для локального клона один раз установите Git LFS, затем подтяните объект:

```bash
git lfs install
git lfs pull
```

Kaggle runner умеет обнаружить pointer и скачать объект напрямую, если включён Internet. Чекпоинты и другие результаты обучения исключены из Git через `.gitignore`.

---

## Автосохранение результатов на Google Диск

Все 6 обучающих скриптов после завершения обучения и инференса автоматически копируют результаты в отдельную подпапку лабораторной работы через общий модуль [`gdrive_utils.py`](gdrive_utils.py):

- **В Google Colab:** при необходимости автоматически монтируется `/content/drive` и файлы сохраняются в `/content/drive/MyDrive/cv-dl-results/<лаба>/`.
- **Локально (Google Drive Desktop):** ищется папка синхронизации (`My Drive` / `Мой диск`) и результаты складываются в `cv-dl-results/<лаба>/`.
- **Явный путь (`GDRIVE_DIR`):** можно задать произвольную папку через переменную окружения, например:

  ```bash
  export GDRIVE_DIR="$HOME/GoogleDriveBackup"
  ```

Сохраняются все итоговые артефакты: веса моделей (`cnn_model.pth`, `animal_cv2_model.pth`, `unet_model.pth`, `animal_model.pth`), файлы `submission.csv`, class mapping, подобранный порог сегментации и папка масок `predictions/`, а для YOLO-работ — конфиг `.yaml` и папка `runs/` с чекпоинтами и графиками. Если Google Диск не подключён, скрипт выводит предупреждение и не прерывает работу.

---

## Используемый стек

- **Язык:** Python 3.12
- **Глубокое обучение и CV:** `PyTorch`, `Torchvision`, `Ultralytics (YOLOv8)`, `segmentation-models-pytorch`, `Albumentations`, `OpenCV`, `Pillow`
- **Анализ данных и визуализация:** `NumPy`, `Pandas`, `scikit-learn`, `Matplotlib`, `PyYAML`, `tqdm`

---

## Запуск всех обучающих лабораторных на Kaggle

Подготовлен notebook [`kaggle/Run_All_Training_Labs.ipynb`](kaggle/Run_All_Training_Labs.ipynb): он находит прикреплённый Kaggle Dataset с этим репозиторием, подключает изображения без копирования в рабочую папку и последовательно запускает шесть training-скриптов. Submission-файлы, веса, логи и графики складываются в `/kaggle/working/cv-dl-results`.

Краткая инструкция и список запускаемых работ — [`kaggle/README.md`](kaggle/README.md). Если в Kaggle Dataset `train.json` для DL Lab 03 остался LFS pointer, notebook при включённом Internet автоматически попробует получить объект из GitHub LFS и проверит его размер и SHA-256. Если GitHub LFS недоступен, загрузите Dataset с настоящим JSON. Включите в Kaggle Internet и GPU, затем нажмите **Run All**. DL Lab 02 пока не имеет training-реализации.

---

## Быстрый старт

1. Установите Git LFS, затем клонируйте репозиторий и подтяните крупный объект DL Lab 03:

   ```bash
   git lfs install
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
