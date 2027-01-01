#!/bin/sh
# Requires freshly prepared Phase 23 harness. Paths must be absolute.
set -eu
py=$1
candidate=$2
panel=$3
out=$4
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$out/probes"
for f in run.sh verify.py summarize.py test_access.py conftest.py;do
 cp "$panel/probes/$f" "$out/probes/"
done
cp "$here/test_twins.py" "$out/probes/"
"$py" - "$out/probes/conftest.py" <<'PY'
import sys
from pathlib import Path
p=Path(sys.argv[1])
s=p.read_text()
# Record the unmodified judgments of these independent synthetic readers.
s=s[:s.index("                    if purpose == 'standalone_reply':")]+"""                    if purpose in ('standalone_reply','decline_direction','decline_independent'):
                        call['evidence']=json.loads(inference.prompt.split('\\n\\n',1)[1])
                    res=generate(inference)
"""+s[s.index("                    call.update(value=res.json_value)"):]
p.write_text(s)
PY
for suite in mixed time grants;do
   case "$suite" in
       grants) target=test_access.py;;
       *) target="test_twins.py::test_$suite";;
   esac
   (sh "$out/probes/run.sh" "$py" "$candidate" "$out/$suite/1" "$target" || test "$?" = 1) &
done
wait
for suite in mixed time grants;do
   "$py" "$out/probes/summarize.py" "$out/$suite"
   "$py" "$out/probes/verify.py" "$out/$suite"
done
