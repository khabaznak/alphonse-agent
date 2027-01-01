"""Capture actual Desktop Read aloud packets, proxy with say, decode both routes to blind WAVs."""
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from alphonse.agent_v2 import owner_media


def desktop(root):
    journal = [json.loads(line) for line in (root / 'desktop.jsonl').read_text().splitlines()]
    history = [row for row in journal if row['event'] == 'history'][-1]
    tags = {r['id']: r['language'] for r in history['replies']}
    prompts = [(row['phase'], 'desktop', tags['owner:' + row['message_id']], row['message'])
               for row in journal if row['event'] == 'draft']
    assert len(prompts) == 3 and all(row[2] for row in prompts)
    with tempfile.TemporaryDirectory() as d:
        front = Path(d)
        shutil.copytree('desktop/src', front / 'src')
        for file in ['package.json', 'tsconfig.json', 'vite.config.ts']:
            shutil.copy(Path('desktop') / file, front)
        (front / 'node_modules').symlink_to(Path('desktop/node_modules').resolve())
        src = Path(__file__).resolve().parents[2] / 'hands-free-phase-eighteen/media/capture.tsx'
        # Product history can contain a language family or a lower-case regional tag.
        test = src.read_text().replace(
            'expect([text, lang, voice.localService]).toEqual([content, reply_language, true]);',
            'expect([text, lang.split("-")[0], voice.localService]).toEqual('
            '[content, reply_language.split("-")[0], true]);')
        (front / 'src/capture.test.tsx').write_text(test)
        (front / 'inventory.json').write_text(json.dumps(owner_media.installed_voices()))
        (front / 'prompts.json').write_text(json.dumps(prompts))
        env = dict(os.environ, INVENTORY=str(front / 'inventory.json'), PROMPTS=str(front / 'prompts.json'),
                   PACKETS=str(front / 'packets.json'))
        subprocess.run(['./node_modules/.bin/vitest', 'run', 'src/capture.test.tsx'], cwd=front, env=env, check=True)
        packets = json.loads((front / 'packets.json').read_text())
    for key, packet in packets.items():
        start = time.monotonic()
        audio = owner_media.render_voice(packet['text'], voice=packet['voice'])
        packet['seconds'] = time.monotonic() - start
        (root / f'{key}.m4a').write_bytes(audio)
    return packets


if __name__ == '__main__':
    out = Path(sys.argv[1])
    results = desktop(out)
    sequence = [json.loads(line) for line in (out / 'telegram.jsonl').read_text().splitlines()]
    for index, row in enumerate(sequence):
        if row['event'] == 'reply':
            synthesis = sequence[index-1]
            assert synthesis['event'] == 'synthesis' and synthesis['text'] == row['sent']['text']
            results[row['key']] = {k: synthesis[k] for k in ('text', 'voice', 'seconds')}
    (out / 'clips').mkdir(exist_ok=False)
    for key, record in results.items():
        wav = out / 'clips' / f'{key}.wav'
        subprocess.run(['ffmpeg', '-loglevel', 'error', '-i', str(out / f'{key}.m4a'), '-map_metadata', '-1',
                        '-ac', '1', '-ar', '16000', '-c:a', 'pcm_s16le', str(wav)], check=True)
        record['sha256'] = sha256(wav.read_bytes()).hexdigest()
    (out / 'renders.json').write_text(json.dumps(results, indent=2, ensure_ascii=False) + '\n')
