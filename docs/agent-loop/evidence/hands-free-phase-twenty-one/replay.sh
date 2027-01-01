#!/bin/sh
# Reuse the Phase 20 harness in a new directory. No live model or delivery.
set -eu
py=$1
source_dir=$2
out=$3
here=$(cd "$(dirname "$0")" && pwd)
old="$here/../hands-free-phase-twenty/tester"
mkdir "$out"
unzip -q "$old/probes.zip" -d "$out/probes"
"$py" "$here/adapt_claims.py" "$out/probes"
"$py" "$here/adapt.py" "$out/probes"
cd "$out/probes"
"$py" - "$old" <<'PY'
import json,sys
from pathlib import Path
cases=[]
for group in ['panel','extended','recovery','size','delay']:
    cases.extend(json.loads((Path(sys.argv[1])/(group+'.json')).read_text())['cases'])
assert len(cases)==len(set(cases))==256
Path('all.txt').write_text('\n'.join(cases)+'\n')
PY
set -f
for group in 1 2 3 4 5 6
do
    sh run.sh "$py" "$source_dir" "$out/run/$group" $(awk -v x="$group" '(NR-1)%6==x-1' all.txt) &
done
wait
"$py" summarize.py "$out/run"
"$py" verify.py "$out/run"
"$py" - "$out/run/summary.json" <<'PY'
import json,sys
from pathlib import Path
report=json.loads(Path(sys.argv[1]).read_text())
assert set(report['cases'])==set(Path('all.txt').read_text().splitlines())
assert not report['failures']
PY
