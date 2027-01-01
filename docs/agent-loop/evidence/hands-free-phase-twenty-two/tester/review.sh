#!/bin/sh
# Run from a fresh coordinator rehearsal directory with the given final candidate.
set -eu
python=$1
candidate=$2
panel=$3
out=$4
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$out/probes" "$out/controls"
for name in run.sh summarize.py verify.py test_blind_en.py conftest.py; do
    cp "$panel/probes/$name" "$out/probes/"
done
cp "$here/test_precision.py" "$here/test_ordinary.py" "$out/probes/"
cp "$out/probes/"* "$out/controls/"
cp "$panel/probes/test_access.py" "$out/controls/"
"$python" - "$out/controls/conftest.py" <<'PY'
from pathlib import Path
import sys
file=Path(sys.argv[1])
s=file.read_text()
assert 'content = projections.get(text, text)' in s
s=s.replace('content = projections.get(text, text)', '''content = projections.get(text, text)
                        for prefix in ('Programé un aviso. ', 'I saved a reminder. '):
                            if text.startswith(prefix):
                                effect, content = 'create', text[len(prefix):]''')
file.write_text(s)
PY
# Preserve failing evidence and require a complete report.
sh "$out/probes/run.sh" "$python" "$candidate" "$out/final/1" test_precision.py 'test_blind_en.py::test_en[stale_paraphrase]' || test "$?" = 1
OMIT_EFFECTS=1 CORRUPT_CONTENT=1 sh "$out/probes/run.sh" "$python" "$candidate" "$out/ordinary/1" test_ordinary.py || test "$?" = 1
sh "$out/controls/run.sh" "$python" "$candidate" "$out/control/1" test_ordinary.py test_access.py || test "$?" = 1
for name in final ordinary control;do
    "$python" "$out/probes/summarize.py" "$out/$name"
    "$python" "$out/probes/verify.py" "$out/$name"
done
