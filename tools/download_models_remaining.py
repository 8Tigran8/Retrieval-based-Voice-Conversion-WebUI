#!/usr/bin/env python3
"""
Скачивает только pretrained_v2 и uvr5_weights (если hubert, pretrained, rmvpe уже есть).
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
        print("Установите: pip install huggingface_hub")
        return 1

    print("Скачиваю только pretrained_v2 и uvr5_weights...")
    cache = snapshot_download(
        repo_id=REPO_ID,
        local_dir=BASE_DIR / "_hf_download",
        local_dir_use_symlinks=False,
        allow_patterns=["pretrained_v2/*", "uvr5_weights/*"],
    )
    root = Path(cache)

    def copy_into(src: Path, dst_dir: Path):
        dst_dir.mkdir(parents=True, exist_ok=True)
        for f in src.rglob("*"):
            if f.is_file():
                rel = f.relative_to(src)
                (dst_dir / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, dst_dir / rel)

    if (root / "pretrained_v2").exists():
        copy_into(root / "pretrained_v2", BASE_DIR / "assets/pretrained_v2")
    if (root / "uvr5_weights").exists():
        copy_into(root / "uvr5_weights", BASE_DIR / "assets/uvr5_weights")

    shutil.rmtree(BASE_DIR / "_hf_download", ignore_errors=True)
    print("Готово: assets/pretrained_v2 и assets/uvr5_weights")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
