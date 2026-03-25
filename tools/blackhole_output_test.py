#!/usr/bin/env python3
"""
Проверка: идёт ли звук на ВЫХОД BlackHole (полоса «входа» BlackHole в настройках
должна дергаться, пока скрипт играет).

Запуск (из корня репозитория):
  python3 tools/blackhole_output_test.py
  python3 tools/blackhole_output_test.py --device "BlackHole"

Пока играет 5 сек: Системные настройки → Звук → Вход → BlackHole 2ch — смотреть индикатор.
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import sounddevice as sd

SR = 48000
DURATION = 5.0
FREQ = 440.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--device",
        default="BlackHole",
        help="Подстрока имени устройства вывода (по умолчанию BlackHole)",
    )
    args = parser.parse_args()
    needle = args.device.lower()

    sd._terminate()
    sd._initialize()
    devices = sd.query_devices()
    hostapis = sd.query_hostapis()
    for h in hostapis:
        for i in h["devices"]:
            devices[i]["hostapi_name"] = h["name"]

    candidates = [
        (d["index"], d["name"])
        for d in devices
        if d["max_output_channels"] > 0 and needle in d["name"].lower()
    ]
    if not candidates:
        print("Не найден выход с подстрокой %r. Доступные выходы:" % args.device)
        for d in devices:
            if d["max_output_channels"] > 0:
                print(" ", d["index"], d["name"])
        sys.exit(1)
    if len(candidates) > 1:
        print("Несколько устройств, берём первое:", candidates)
    dev_id, dev_name = candidates[0]
    print("Выход: [%s] %s" % (dev_id, dev_name))
    print(
        "Откройте: Системные настройки → Звук → Вход → BlackHole 2ch\n"
        "Следите за индикатором уровня следующие %.0f с…" % DURATION
    )

    t = np.arange(int(SR * DURATION)) / SR
    # Стерео, одинаковый сигнал в L/R
    tone = (0.2 * np.sin(2 * np.pi * FREQ * t)).astype(np.float32)
    stereo = np.column_stack([tone, tone])

    try:
        sd.play(stereo, samplerate=SR, device=dev_id, blocking=True)
    except Exception as e:
        print("Ошибка воспроизведения:", e)
        sys.exit(1)

    print("Готово. Ползунок при игре двигался?")
    print(
        "  Да  → BlackHole рабочий; если RVC тихий — смотрите доступ к микрофону для Терминала."
    )
    print("  Нет → переустановите BlackHole или проверьте другое устройство в списке.")


if __name__ == "__main__":
    main()
