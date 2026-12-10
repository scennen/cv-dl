# DL Lab 01 — Классификация изображений животных (10 классов)

## Цель работы

Реализовать и обучить свёрточную нейронную сеть для классификации изображений животных по 10 классам и сформировать файл предсказаний для тестового набора.

---

## Данные

- **Ссылка на набор данных:** [Яндекс Диск](https://disk.yandex.ru/d/2qp-Kum04Fb-CA) | [Пример обучения (GitHub)](https://github.com/kirilman/dlpython_course/blob/master/04_transfer_learning/pytorch/animals.ipynb)
- **Обучающая выборка (`dl1_animals/train/`):** изображения по `10` классам
- **Тестовая выборка (`dl1_animals/test/test/`):** `2 440` изображений без разметки
- **Метрика:** `Accuracy = число верных предсказаний / общее число тестовых изображений`, `Балл = 100 × Accuracy` (максимум `100`)
- **Таблица соответствия классов ([`label_map.csv`](dl1_animals/label_map.csv)):** метки назначены в алфавитном порядке папок:

| `target` | `name` | `target` | `name` |
| :---: | :--- | :---: | :--- |
| `0` | `butterfly` | `5` | `elephant` |
| `1` | `cat` | `6` | `horse` |
| `2` | `chicken` | `7` | `sheep` |
| `3` | `cow` | `8` | `spider` |
| `4` | `dog` | `9` | `squirrel` |

---

## Реализация

Основной скрипт обучения и инференса — [`train_cnn.py`](dl1_animals/train_cnn.py):

1. **Подготовка данных (`AnimalDataset`, `build_rows`):**
   - Чтение маппинга классов из `label_map.csv` и сбор всех изображений из подпапок `train/`.
   - Стратифицированное разбиение на `train` / `val` (`85% / 15%`, `random_state=42`).
   - Приведение к размеру `128×128` и нормализация со статистиками ImageNet.
2. **Архитектура `AnimalCNN`:**
   - 3 свёрточных блока (`Conv2d(3→32→64→128, kernel_size=3, padding=1)` + `ReLU` + `MaxPool2d(2)`).
   - Классификатор: `Flatten` → `Linear(128×16×16, 256)` → `ReLU` → `Dropout(0.3)` → `Linear(256, 10)`.
3. **Обучение и инференс:**
   - `CrossEntropyLoss`, оптимизатор `Adam(lr=1e-3)`, `batch_size=32`, `15` эпох.
   - Сохранение лучшего чекпоинта по `val_acc` в `animal_model.pth`.
   - Предсказание меток для `test/` и экспорт в `submission.csv`.

---

## Формат итогового файла

- Кодировка — UTF-8, разделитель — запятая `,`
- Первая строка — заголовок `FILE_NAME,TARGET`
- Ровно `2 440` строк с предсказаниями (имя файла из `test/test/` с расширением, без пути; метка от `0` до `9`):

```csv
FILE_NAME,TARGET
image_001.jpeg,4
image_002.jpg,0
image_003.png,8
```

---

## Запуск

```bash
cd deep_learning/01_DL_animal_classification/dl1_animals
python train_cnn.py
```
