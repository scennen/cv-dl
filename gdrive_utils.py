# Вспомогательный модуль для автоматического сохранения результатов обучения на Google Диск.
# Поддерживает Google Colab (/content/drive/MyDrive), Google Drive Desktop и переменную GDRIVE_DIR.

import os
import shutil
import sys
from pathlib import Path
from typing import Iterable, Optional


def _is_colab() -> bool:
    """Проверяет, запущен ли скрипт в среде Google Colab."""
    return (
        'google.colab' in sys.modules
        or 'COLAB_RELEASE_TAG' in os.environ
        or Path('/content').is_dir()
    )


def _mount_colab_drive() -> Optional[Path]:
    """Возвращает путь к MyDrive в Colab и при необходимости монтирует Google Диск."""
    colab_mydrive = Path('/content/drive/MyDrive')
    if colab_mydrive.exists():
        return colab_mydrive

    if _is_colab():
        try:
            from google.colab import drive
            drive.mount('/content/drive')
            if colab_mydrive.exists():
                return colab_mydrive
        except Exception as err:
            print(f'[Google Drive] Не удалось смонтировать диск в Colab: {err}')
    return None


def _find_local_drive_root() -> Optional[Path]:
    """Ищет папку локальной синхронизации Google Drive Desktop."""
    home = Path.home()
    candidates = []

    # macOS: стандартное расположение Google Drive Desktop в CloudStorage
    cloud_storage = home / 'Library' / 'CloudStorage'
    if cloud_storage.exists():
        for gdrive_dir in sorted(cloud_storage.glob('GoogleDrive-*')):
            candidates.extend([
                gdrive_dir / 'My Drive',
                gdrive_dir / 'Мой диск',
                gdrive_dir / 'MyDrive',
            ])

    # дополнительные типовые пути для macOS, Linux и Windows
    candidates.extend([
        home / 'Google Drive' / 'My Drive',
        home / 'Google Drive' / 'Мой диск',
        home / 'Google Drive',
        home / 'GoogleDrive',
        Path('G:/My Drive'),
        Path('G:/Мой диск'),
    ])

    for path in candidates:
        if path.exists() and path.is_dir():
            return path
    return None


def resolve_target_dir(lab_name: str, folder_name: str = 'cv-dl-results') -> Optional[Path]:
    """Определяет папку на Google Диске для сохранения артефактов конкретной лабы."""
    # если путь явно указан через GDRIVE_DIR, используем его в первую очередь
    env_dir = os.environ.get('GDRIVE_DIR', '').strip()
    if env_dir:
        base_path = Path(env_dir).expanduser()
        if str(base_path).startswith('/content/drive'):
            _mount_colab_drive()
        return base_path / lab_name

    # иначе пробуем Google Colab, затем локальный Google Drive Desktop
    colab_root = _mount_colab_drive()
    if colab_root is not None:
        return colab_root / folder_name / lab_name

    local_root = _find_local_drive_root()
    if local_root is not None:
        return local_root / folder_name / lab_name

    return None


def _copy_item(src: Path, dst: Path) -> None:
    """Копирует файл или папку на диск (используем copyfile без копирования метаданных FUSE)."""
    if src.resolve() == dst.resolve():
        return
    if src.is_dir():
        shutil.copytree(src, dst, dirs_exist_ok=True, copy_function=shutil.copyfile)
    else:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)


def save_results_to_gdrive(lab_name: str, paths: Iterable[Path]) -> Optional[Path]:
    """Копирует файлы и папки с результатами обучения в подпапку лабы на Google Диске."""
    target_dir = resolve_target_dir(lab_name)
    if target_dir is None:
        print(
            '[Google Drive] Папка Google Диска не найдена, автосохранение пропущено. '
            'Запустите в Google Colab, подключите Google Drive Desktop или задайте GDRIVE_DIR.'
        )
        return None

    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        copied = []
        for raw_path in paths:
            src = Path(raw_path)
            if not src.exists():
                continue
            dst = target_dir / src.name
            _copy_item(src, dst)
            copied.append(src.name)

        if copied:
            print(f'[Google Drive] Результаты сохранены в {target_dir}: {", ".join(copied)}')
        else:
            print(f'[Google Drive] Нет готовых файлов для копирования в {target_dir}')
        return target_dir
    except Exception as err:
        print(f'[Google Drive] Ошибка при сохранении результатов: {err}')
        return None
