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
   - Чтение класса и целевого ID из `label_map.csv`, сбор изображений из подпапок `train/`, стратифицированное разбиение `85% / 15%`.
   - Вход `224×224`, ImageNet-нормализация, random resized crop, horizontal flip, color jitter и random erasing.
   - Умеренное балансирование семплирования для редкого класса `cat`.
2. **Архитектура:**
   - Предобученная на ImageNet `ResNet50` с dropout и новой головой на 10 классов; backbone и голова обучаются с разными learning rate.
3. **Обучение и инференс:**
   - `AdamW`, label smoothing, scheduler по validation accuracy, early stopping (до `40` эпох), сохранение лучшего checkpoint.
   - TTA для исходного и зеркального изображения; `animal_model.pth`, `class_mapping.json` и `submission.csv` сохраняются локально и копируются на Google Диск.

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
