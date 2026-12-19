"""Rasterize every page or reject the entire attachment. No document scripting."""

from pathlib import Path
import subprocess
import tempfile

# The fixed JavaScript bridge calls the macOS PDFKit framework only. Never
# interpolate a filename, document text or user input into executable code.
_RENDER = """
ObjC.import('PDFKit')
ObjC.import('AppKit')
function run(args) {
    const root = args[0]
    const url = $.NSURL.fileURLWithPath(root + '/input.pdf')
    const doc = $.PDFDocument.alloc.initWithURL(url)
    if (!doc || doc.isLocked || !doc.pageCount) throw Error('invalid')
    if (doc.pageCount > Number(args[1])) return 'too_large'
    for (let i = 0; i < doc.pageCount; i++) {
        const page = doc.pageAtIndex(i)
        const image = page.thumbnailOfSizeForBox($.NSMakeSize(1600, 1600), 1)
        const bitmap = $.NSBitmapImageRep.imageRepWithData(image.TIFFRepresentation)
        const data = bitmap.representationUsingTypeProperties(4, $.NSDictionary.dictionary)
        if (!data.writeToFileAtomically(root + '/' + i + '.png', true)) throw Error('invalid')
    }
    return String(doc.pageCount)
}
"""


def pdf_pages(data: bytes, remaining: int) -> list[bytes]:
    if not Path('/usr/bin/osascript').exists():
        raise ValueError('owner_media_unsupported')
    with tempfile.TemporaryDirectory(prefix='alphonse-pdf-') as tmp:
        root = Path(tmp)
        (root / 'input.pdf').write_bytes(data)
        try:
            result = subprocess.run(
                ['/usr/bin/osascript', '-l', 'JavaScript', '-e', _RENDER, tmp, str(remaining)],
                stdin=subprocess.DEVNULL, capture_output=True, timeout=20, check=True)
            if result.stdout.strip() == b'too_large':
                raise ValueError('owner_media_too_large')
            count = int(result.stdout)
            if not 0 < count <= remaining:
                raise ValueError('owner_media_invalid')
            return [(root / f'{i}.png').read_bytes() for i in range(count)]
        except (OSError, subprocess.SubprocessError):
            raise ValueError('owner_media_unavailable') from None
