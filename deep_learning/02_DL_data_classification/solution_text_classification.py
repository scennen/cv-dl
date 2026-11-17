"""DL Lab 2: классификация текста на русском языке (PyTorch).

Задание: любой русский датасет для классификации; только полносвязные /
1D-свертки / LSTM / GRU; без предобученных сетей; train/test делим сами;
Keras или PyTorch.

Датасет: "Lenta.ru News Dataset" (https://github.com/yutkin/Lenta.Ru-News-Dataset)
— новости lenta.ru с рубриками (topic). Задача: многоклассовая классификация
рубрик по тексту новости.

Запуск:
    python solution_text_classification.py

Скрипт сам скачает датасет (если его нет рядом) и обучит модель:
    1) Embedding -> BiLSTM -> FC
    2) резерв: Embedding -> TextCNN (1D-свертки) -> FC
Сравнивает обе модели на test — это удобно показать на защите.

Если скачивание недоступно, положите файл lenta-ru-news.csv.gz
(или .csv) в эту папку и запустите снова.
"""
import csv
import gzip
import io
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent
DATA_GZ = ROOT / 'lenta-ru-news.csv.gz'
DATA_CSV = ROOT / 'lenta-ru-news.csv'
URLS = [
    'https://github.com/yutkin/Lenta.Ru-News-Dataset/releases/download/'
    'v1.0/lenta-ru-news.csv.gz',
]

# Ограничиваем объём, чтобы обучение шло за разумное время на CPU/GPU
N_SAMPLES = 60000       # всего статей (сбалансированно по классам)
TOP_CLASSES = 5         # сколько рубрик берём
MAX_LEN = 120           # слов в статье
VOCAB_SIZE = 30000
EMB_DIM = 100
HIDDEN = 128
BATCH = 64
EPOCHS = 4
SEED = 42


def set_seed(seed=SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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


def download():
    if DATA_GZ.exists() or DATA_CSV.exists():
        return True
    for url in URLS:
        print(f'Скачивание: {url}')
        try:
            urllib.request.urlretrieve(url, DATA_GZ)
            return True
        except Exception as e:
            print(f'  не удалось: {e}')
    print('Скачайте датасет вручную и положите рядом с этим скриптом:')
    print('  lenta-ru-news.csv.gz или lenta-ru-news.csv')
    return False


def read_rows():
    """Читает CSV в память, возвращает [(text, topic), ...]."""
    opener = gzip.open if DATA_GZ.exists() else open
    path = DATA_GZ if DATA_GZ.exists() else DATA_CSV
    print(f'Чтение {path.name} ...')
    texts, topics = [], []
    with opener(path, 'rt', encoding='utf-8', newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            text = (row.get('text') or '').strip()
            topic = (row.get('topic') or '').strip()
            if len(text) > 200 and topic:
                texts.append(text)
                topics.append(topic)
            if len(texts) >= 400000:      # берём не весь датасет (~800k)
                break
    return texts, topics


def build_sample(texts, topics):
    """Топ-N рубрик, сбалансированная выборка N_SAMPLES."""
    counter = Counter(topics)
    classes = [c for c, _ in counter.most_common(TOP_CLASSES)]
    class_to_idx = {c: i for i, c in enumerate(classes)}
    by_class = {c: [] for c in classes}
    for t, c in zip(texts, topics):
        if c in by_class and len(by_class[c]) < N_SAMPLES // TOP_CLASSES:
            by_class[c].append(t)
    sample = [(t, class_to_idx[c]) for c in classes for t in by_class[c]]
    rng = np.random.RandomState(SEED)
    rng.shuffle(sample)
    return sample, classes


TOKENIZERS = str.maketrans('', '', '!?"(),.:;«»—-')


def tokenize(text):
    return text.lower().translate(TOKENIZERS).split()


def build_vocab(texts):
    counter = Counter()
    for t in texts:
        counter.update(tokenize(t))
    vocab = {'<pad>': 0, '<unk>': 1}
    for word, _ in counter.most_common(VOCAB_SIZE - 2):
        vocab[word] = len(vocab)
    return vocab


class TextDataset(Dataset):
    def __init__(self, items, vocab, max_len=MAX_LEN):
        self.data = []
        for text, label in items:
            ids = [vocab.get(w, 1) for w in tokenize(text)][:max_len]
            self.data.append((ids, label))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        ids, label = self.data[idx]
        return torch.tensor(ids, dtype=torch.long), label


def collate(batch):
    # паддинг до максимальной длины в батче
    seqs = [b[0] for b in batch]
    labels = torch.tensor([b[1] for b in batch], dtype=torch.long)
    max_len = max(len(s) for s in seqs)
    padded = torch.zeros(len(seqs), max_len, dtype=torch.long)
    for i, s in enumerate(seqs):
        padded[i, :len(s)] = s
    return padded, labels


class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size, num_classes):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, EMB_DIM, padding_idx=0)
        self.lstm = nn.LSTM(EMB_DIM, HIDDEN, batch_first=True,
                            bidirectional=True)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(HIDDEN * 2, num_classes)

    def forward(self, x):
        emb = self.dropout(self.emb(x))
        out, _ = self.lstm(emb)
        hidden = out[:, -1, :]          # последнее состояние BiLSTM
        return self.fc(self.dropout(hidden))


class TextCNNClassifier(nn.Module):
    """Резервная модель: 1D-свертки (разрешены заданием)."""

    def __init__(self, vocab_size, num_classes):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, EMB_DIM, padding_idx=0)
        self.convs = nn.ModuleList(
            [nn.Conv1d(EMB_DIM, 128, k, padding=k // 2) for k in (3, 4, 5)])
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(128 * 3, num_classes)

    def forward(self, x):
        emb = self.emb(x).transpose(1, 2)          # (B, EMB, L)
        feats = [torch.relu(conv(emb)).max(dim=2).values
                 for conv in self.convs]
        return self.fc(self.dropout(torch.cat(feats, dim=1)))


def train_epoch(model, loader, device, optimizer, criterion):
    model.train()
    loss_sum, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        loss_sum += loss.item() * len(y)
        correct += (logits.argmax(1) == y).sum().item()
        total += len(y)
    return loss_sum / total, correct / total


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct, total = 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        preds = model(x).argmax(1)
        correct += (preds == y).sum().item()
        total += len(y)
    return correct / total


def main():
    set_seed()
    if not download():
        return
    texts, topics = read_rows()
    sample, classes = build_sample(texts, topics)
    print(f'Классы: {classes}')
    print(f'Выборка: {len(sample)} статей')

    n_test = int(len(sample) * 0.2)
    test_items = sample[:n_test]
    train_items = sample[n_test:]
    n_val = int(len(train_items) * 0.1)
    val_items = train_items[:n_val]
    train_items = train_items[n_val:]
    print(f'train={len(train_items)} val={len(val_items)} test={len(test_items)}')

    vocab = build_vocab([t for t, _ in train_items])
    print(f'Размер словаря: {len(vocab)}')

    loaders = {}
    for name, items, shuffle in (('train', train_items, True),
                                 ('val', val_items, False),
                                 ('test', test_items, False)):
        loaders[name] = DataLoader(
            TextDataset(items, vocab), batch_size=BATCH, shuffle=shuffle,
            collate_fn=collate)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    num_classes = len(classes)
    criterion = nn.CrossEntropyLoss()

    results = {}
    for model_name, model_cls in (('BiLSTM', BiLSTMClassifier),
                                  ('TextCNN', TextCNNClassifier)):
        model = model_cls(len(vocab), num_classes).to(device)
        optimizer = optim.Adam(model.parameters(), lr=1e-3)
        best_val = 0.0
        best_state = None
        for epoch in range(1, EPOCHS + 1):
            tr_loss, tr_acc = train_epoch(model, loaders['train'], device,
                                          optimizer, criterion)
            val_acc = evaluate(model, loaders['val'], device)
            print(f'[{model_name}] epoch {epoch} | loss={tr_loss:.4f} '
                  f'train_acc={tr_acc:.4f} val_acc={val_acc:.4f}')
            if val_acc > best_val:
                best_val = val_acc
                best_state = {k: v.cpu().clone()
                              for k, v in model.state_dict().items()}
        model.load_state_dict(best_state)
        test_acc = evaluate(model, loaders['test'], device)
        results[model_name] = test_acc
        torch.save(best_state, ROOT / f'model_{model_name.lower()}.pth')
        print(f'[{model_name}] TEST accuracy = {test_acc:.4f}')

    print('\n=== Итог (оцениваем на test, т.к. train/test делим сами) ===')
    for name, acc in results.items():
        print(f'{name}: test accuracy = {acc:.4f}')

    # Сохраняем словарь и классы, чтобы модель можно было воспроизвести
    import json
    with open(ROOT / 'vocab.json', 'w', encoding='utf-8') as f:
        json.dump({'vocab': vocab, 'classes': classes}, f,
                  ensure_ascii=False)
    print('Словарь и классы сохранены в vocab.json')
    save_artifacts_to_drive(
        files=[ROOT / 'model_bilstm.pth', ROOT / 'model_textcnn.pth',
               ROOT / 'vocab.json'])


if __name__ == '__main__':
    main()
