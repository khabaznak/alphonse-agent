"""Inspect required dynamic imports inside a disposable PyInstaller daemon."""
from hashlib import sha256
from pathlib import Path
import sys

from PyInstaller.archive.readers import CArchiveReader

path = Path(sys.argv[1])
archive = CArchiveReader(str(path))
modules = archive.open_embedded_archive(next(k for k in archive.toc if k.endswith('.pyz')))
for name in ('alphonse.agent_v2.core.intelligence.simple_loop.owner_decline_direction',
             'dateparser.data.date_translation_data.en', 'dateparser.data.date_translation_data.es',
             'text_to_num'):
    assert name in modules.toc, name
    print('included', name)
native = [k for k in archive.toc if 'text2num' in k and k.endswith('.so')]
assert native
print('native', native)
print('daemon', sha256(path.read_bytes()).hexdigest())
