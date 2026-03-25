#!/usr/bin/env python3
"""
Быстрая загрузка всех моделей RVC одной командой через Hugging Face Hub.
Качает репозиторий целиком (параллельно), затем раскладывает файлы в assets/.
Установка: pip install huggingface_hub
"""

import shutil
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
REPO_ID = "lj1995/VoiceConversionWebUI"


def main():
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("Установите huggingface_hub: pip install huggingface_hub")
        return 1

    print("Скачиваю весь репозиторий с Hugging Face (одна сессия, параллельно)...")
    cache = snapshot_download(
        repo_id=REPO_ID,
        local_dir=BASE_DIR / "_hf_download",
        local_dir_use_symlinks=False,
    )
    root = Path(cache)

    def copy_into(src: Path, dst_dir: Path):
        dst_dir.mkdir(parents=True, exist_ok=True)
        if src.is_file():
            shutil.copy2(src, dst_dir / src.name)
        else:
            for f in src.rglob("*"):
                if f.is_file():
                    rel = f.relative_to(src)
                    (dst_dir / rel).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(f, dst_dir / rel)

    print("Раскладываю файлы в assets/...")
    if (root / "hubert_base.pt").exists():
        copy_into(root / "hubert_base.pt", BASE_DIR / "assets/hubert")
    if (root / "rmvpe.pt").exists():
        copy_into(root / "rmvpe.pt", BASE_DIR / "assets/rmvpe")
    if (root / "pretrained").exists():
        copy_into(root / "pretrained", BASE_DIR / "assets/pretrained")
    if (root / "pretrained_v2").exists():
        copy_into(root / "pretrained_v2", BASE_DIR / "assets/pretrained_v2")
    if (root / "uvr5_weights").exists():
        copy_into(root / "uvr5_weights", BASE_DIR / "assets/uvr5_weights")

    print("Удаляю временную папку _hf_download...")
    shutil.rmtree(BASE_DIR / "_hf_download", ignore_errors=True)

    print("Готово. Модели лежат в assets/.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
