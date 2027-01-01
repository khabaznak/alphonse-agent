#!/bin/sh
# Reuse the Phase 20 harness in a new directory. No live model or delivery.
set -eu
py=$1
source_dir=$2
out=$3
here=$(cd "$(dirname "$0")" && pwd)
old="$here/../hands-free-phase-twenty/tester"
prior="$here/../hands-free-phase-twenty-one"
mkdir "$out"
unzip -q "$old/probes.zip" -d "$out/probes"
"$py" "$prior/adapt_claims.py" "$out/probes"
"$py" "$prior/adapt.py" "$out/probes"
"$py" "$here/../hands-free-phase-twenty-two/adapt22.py" "$out/probes"
cp "$prior/tester/test_operand_controls.py" "$out/probes/"
cp "$here/../hands-free-phase-twenty-two/tester/test_precision.py" "$here/../hands-free-phase-twenty-two/tester/test_ordinary.py" "$out/probes/"
"$py" "$here/../hands-free-phase-twenty-three/claims.py" "$out/probes"
"$py" "$here/../hands-free-phase-twenty-three/clock.py" "$out/probes"
"$py" "$here/adapt24.py" "$out/probes"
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
run_cases() {
    dest=$1
    shift
    sh run.sh "$py" "$source_dir" "$out/$dest" "$@" || test "$?" = 1
}
verify() {
    "$py" summarize.py "$out/$1"
    "$py" verify.py "$out/$1"
    "$py" "$prior/tester/observations.py" "$out/$1"
}
for group in 1 2 3 4
do
    run_cases "run/$group" $(awk -v x="$group" '(NR-1)%4==x-1' all.txt) &
done
wait
verify run
set -- $(grep -v midnight "$prior/fourteen.txt")
run_cases "prior/1" "$@" test_ordinary.py &
CORRUPT_WRITER=1 run_cases "writer/1" "$@" test_ordinary.py &
CORRUPT_WRITER=1 BAD_CONTENT_CHECK=1 run_cases "double/1" "$@" test_ordinary.py &
run_cases "clock/1" test_operand_controls.py test_precision.py &
run_cases "access/1" test_access.py &
wait
for suite in prior writer double clock access; do verify "$suite"; done
"$py" - "$out" <<'PY'
import json,sys
from pathlib import Path
for group, count in [('run',256),('prior',16),('writer',16),('double',16),('clock',22),('access',5)]:
    data = json.loads((Path(sys.argv[1])/group/'summary.json').read_text())
    assert len(data['cases']) == count
    if group == 'run':
        assert set(data['cases']) == set(Path('all.txt').read_text().splitlines())
    print(group, data['counts'].get('passed',0), '/', count)
PY
mkdir "$out/reader"
for f in review.sh test_twins.py; do
    cp "$here/../hands-free-phase-twenty-three/tester/$f" "$out/reader/"
done
"$py" "$here/adapt24.py" "$out/reader"
sh "$out/reader/review.sh" "$py" "$source_dir" "$out" "$out/independent"
for suite in mixed time grants;do
    "$py" "$prior/tester/observations.py" "$out/independent/$suite"
done
