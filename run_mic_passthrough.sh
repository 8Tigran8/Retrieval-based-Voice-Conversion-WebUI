#!/bin/bash
# Тест: микрофон → BlackHole без RVC (диагностика маршрута и прав доступа)
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1
exec python3 tools/mic_passthrough_blackhole.py "$@"
