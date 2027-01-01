#!/bin/bash
# Use only with disposable copies of 270e646d and the Phase 20 trial patch.
set -eu
E=$(cd "$(dirname "$0")" && pwd)
PREV="$E/../../hands-free-phase-twenty"
export PYTHONPATH=.
"$PY" - "$E" "$BASE" "$TRIAL" <<'PY'
from pathlib import Path
import runpy
import sys

audit = runpy.run_path(str(Path(sys.argv[1]) / 'audit.py'))
for arm, folder in zip(('base', 'trial'), sys.argv[2:]):
    if audit['digest'](Path(folder)) != audit['SOURCES'][arm]:
        raise SystemExit(f'unexpected {arm} source')
PY
mkdir -p "$OUT"
for item in base:cook1 trial:cook1 trial:offset1 base:offset1 trial:book base:book trial:cook2 base:cook2 base:offset2 trial:offset2 trial:10 trial:12
do
    arm=${item%:*}
    if [ "$arm" = base ]; then cd "$BASE"; else cd "$TRIAL"; fi
    trial=${item#*:}
    path="$OUT/${arm}_$trial"
    echo "$(date -u) $item"
    if [ "$trial" = 10 ] || [ "$trial" = 12 ]; then
        "$PY" "$PREV/timing/rehearse.py" "$path.jsonl" "$trial" > "$path.log" 2>&1
    else
        "$PY" "$PREV/exercise.py" --case "${trial%[12]}" --model gpt-6.3-astra --journal "$path.jsonl" > "$path.log" 2>&1
    fi
done
date -u
