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

1. [`train_cnn.py`](cv2%20classification%20animal/train_cnn.py) — transfer-learning пайплайн на PyTorch:
   - Поддерживает подпапки классов и плоские имена `<class>_<id>.jpg`; если присутствует `class_names.csv`, использует его `label`/`target` для точных ID в посылке.
   - Стратифицированное разбиение `80% / 20%`; `ResNet18` с ImageNet-весами, вход `224×224`, умеренные spatial/color аугментации и мягкое балансирование редких классов.
   - `AdamW` с разными learning rate для backbone и классификационной головы, scheduler по validation accuracy, early stopping и выбор лучшего checkpoint.
   - TTA по горизонтальному отражению; артефакты — `animal_cv2_model.pth`, `class_mapping.json` и `submission.csv`.
   - Если весов ImageNet нет локально и загрузка недоступна, выводится предупреждение и включается fallback на обучение с нуля; для лучшего качества нужен доступный pretrained checkpoint.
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
