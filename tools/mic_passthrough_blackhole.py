#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Прямой проход: микрофон → выход BlackHole (БЕЗ RVC).

Если при этом в «Системные настройки → Звук → Вход → BlackHole» ползунок
двигается — BlackHole и доступ к микрофону в порядке, искать баг в RVC.
Если не двигается — микрофон для Терминала / не то устройство / BlackHole.

  cd /path/to/RVC
  python3 tools/mic_passthrough_blackhole.py

Остановка: Ctrl+C
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import sounddevice as sd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="MacBook Pro", help="Подстрока имени входа")
    parser.add_argument("--output", default="BlackHole", help="Подстрока имени выхода")
    parser.add_argument(
        "--hostapi", default="", help="Подстрока host API, пусто = первый"
    )
    args = parser.parse_args()

    sd._terminate()
    sd._initialize()
    devices = sd.query_devices()
    hostapis = sd.query_hostapis()
    for h in hostapis:
        for i in h["devices"]:
            devices[i]["hostapi_name"] = h["name"]

    if args.hostapi:
        api = None
        for h in hostapis:
            if args.hostapi.lower() in h["name"].lower():
                api = h["name"]
                break
        if not api:
            print("Нет host API:", args.hostapi)
            sys.exit(1)
    else:
        api = hostapis[0]["name"]

    in_names, out_names, in_ids, out_ids = [], [], [], []
    for d in devices:
        if d["hostapi_name"] != api:
            continue
        if d["max_input_channels"] > 0:
            in_names.append(d["name"])
            in_ids.append(d["index"])
        if d["max_output_channels"] > 0:
            out_names.append(d["name"])
            out_ids.append(d["index"])

    def resolve(names, ids, sub):
        s = sub.lower()
        m = [(n, i) for n, i in zip(names, ids) if s in n.lower()]
        if len(m) != 1:
            print("Кандидаты для %r:" % sub, m)
            sys.exit(1)
        return m[0][1], m[0][0]

    dev_in, name_in = resolve(in_names, in_ids, args.input)
    dev_out, name_out = resolve(out_names, out_ids, args.output)

    di = sd.query_devices(dev_in)
    do = sd.query_devices(dev_out)
    sr_in = int(di["default_samplerate"])
    sr_out = int(do["default_samplerate"])
    # Часто 48000 для обоих на Mac; если разные — берём входной SR (PortAudio ресэмплит при необходимости)
    sr = sr_in
    print("Host API:", api)
    print("Вход:  [%s] %s default_sr=%s" % (dev_in, name_in, sr_in))
    print("Выход: [%s] %s default_sr=%s" % (dev_out, name_out, sr_out))
    print("Поток: samplerate=%s ch (1 -> 2), latency=high" % sr)
    print("Откройте Звук → Вход → BlackHole и говорите в микрофон. Ctrl+C — стоп.\n")

    block = max(int(sr * 0.05), 256)

    def callback(indata, outdata, frames, t, status):
        if status:
            print("status:", status, flush=True)
        x = indata[:, 0] if indata.shape[1] == 1 else indata.mean(axis=1)
        g = 3.0  # усиление — индикатор в настройках лучше виден
        x = np.clip(x * g, -1.0, 1.0)
        for c in range(outdata.shape[1]):
            outdata[:, c] = x

    stream = sd.Stream(
        device=(dev_in, dev_out),
        samplerate=sr,
        blocksize=block,
        channels=(1, 2),
        dtype="float32",
        callback=callback,
        latency="high",
    )
    stream.start()
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nСтоп.")
    finally:
        stream.stop()
        stream.close()


if __name__ == "__main__":
    main()
