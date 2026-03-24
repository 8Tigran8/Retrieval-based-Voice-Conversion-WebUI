#!/bin/bash
# Realtime RVC без GUI (mic -> BlackHole для «Контур.Толк» и др.)
set -e
cd "$(dirname "$0")"
ROOT="$(pwd)"
# Другой пресет: config.realtime.terminal.try_rmvpe.json (F0 rmvpe, короче блок — если CPU успевает)
CFG="${ROOT}/configs/inuse/config.realtime.terminal.json"

if [[ ! -f "$CFG" ]]; then
  echo "Нет конфига: $CFG"
  exit 1
fi
python3 - "$ROOT" "$CFG" <<'PY'
import json, os, sys
root, cfg_path = sys.argv[1], sys.argv[2]
os.chdir(root)
with open(cfg_path, encoding="utf-8") as f:
    c = json.load(f)
for k in ("pth_path", "index_path"):
    p = c[k]
    if not os.path.isfile(p):
        print(f"Нет файла ({k}): {p}")
        sys.exit(1)
print("Модели на месте:", c["pth_path"], "|", c["index_path"])
PY

echo "Запуск (Ctrl+C — стоп)…"
export PYTHONUNBUFFERED=1
# Меньше конкуренции с аудио: при рывках попробуйте 4 или export RVC_TORCH_NUM_THREADS=4
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-6}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-6}"
# Буфер PortAudio (сек): если всё ещё прерывается — export RVC_STREAM_LATENCY_SEC=0.75
export RVC_STREAM_LATENCY_SEC="${RVC_STREAM_LATENCY_SEC:-0.72}"
# Подробный тайминг каждого блока: export RVC_INFER_QUIET=0
export RVC_INFER_QUIET=1
# FCPE на MPS часто >500ms; для mps в коде по умолчанию FCPE на CPU.
export RVC_FCPE_DEVICE=cpu
# HuBERT+сеть на MPS — долгие паддинги; realtime стабильнее на CPU (M4).
export RVC_FORCE_CPU=1
# GPU Apple: export RVC_FORCE_CPU=0 и при желании RVC_FCPE_DEVICE=mps
# Без SOLA-сдвига (только кроссфейд): часто заметно понятнее речь, чем с argmax-стыком.
export RVC_SIMPLE_CROSSFADE="${RVC_SIMPLE_CROSSFADE:-1}"
# «Проглатывание» слогов на стыке ~каждые block_time с: попробуйте по одной строке:
# export RVC_CROSSFADE_MIN_GAIN=0.12
# export RVC_SOLA_CAP_ZC=2
# Диагностика: каждый блок — export RVC_DEBUG_PERF=1
# Запись в WAV: файл создаётся после ПЕРВОГО полного блока (~3–6 с), лучше путь в $HOME:
#   export RVC_RECORD_OUT="$HOME/Desktop/rvc_out.wav"
#   ./run_realtime_terminal.sh
# При xruns в логе «PortAudio status»: увеличьте RVC_STREAM_LATENCY_SEC или block_time в JSON
# Сдвиг тона без правки JSON: добавьте --pitch 5
exec python3 "${ROOT}/tools/realtime_vc_cli.py" --config "$CFG" "$@"
