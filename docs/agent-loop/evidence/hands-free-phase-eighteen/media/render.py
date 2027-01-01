"""Render fictional speech to a fresh directory. Never start a real Telegram listener."""
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

from alphonse.agent_v2 import owner_media as media
from alphonse.agent_v2.core.intelligence.simple_loop.owner_telegram_listener import TelegramOwnerListener
from test_owner_telegram_listener import Store
from test_owner_telegram_poller import setup

HERE = Path(__file__).resolve().parent
OUT = Path(sys.argv[1])
OUT.mkdir(exist_ok=False)
voices = media.installed_voices()
captures = json.loads(Path(sys.argv[2]).read_text()) if len(sys.argv) > 2 and sys.argv[2] != '-' else {}
results = {}


def telegram(work, tag, caption, prefer):
    queue = setup(work)
    settings = dict(telegram_media=True, telegram_voice=True)
    if prefer:
        settings['telegram_voices'] = {'es': prefer, 'en': ''}
    media.media_settings(queue.db_path, values=settings)
    fixture = TelegramOwnerListener(queue, Store(queue.db_path), 'telegram-test')
    fixture._revision = fixture._record_revision(fixture._current())
    sends = []
    def capture(**payload):
        sends.append(payload)
        return '44'
    fixture._poller = SimpleNamespace(client=SimpleNamespace(send_voice=capture))
    started = time.monotonic()
    send = fixture.prepare_reply(caption, language=tag)
    elapsed = time.monotonic() - started
    assert send(integration_id='telegram-test', chat_id='123', text=caption) == '44'
    payload, = sends
    assert payload['text'] == caption and payload['chat_id'] == '123'
    return payload['audio'], elapsed, media.select_voice(voices, tag, prefer)


source = 'more.json' if len(sys.argv) > 2 and sys.argv[2] == '-' else 'prompts.json'
for key, path, tag, text, *opts in json.loads((HERE / source).read_text()):
    with tempfile.TemporaryDirectory() as tmp:
        if path == 'telegram':
            data, seconds, voice = telegram(Path(tmp), tag, text, opts[0] if opts else '')
        else:
            if not captures:
                continue
            # The listener hears a local rendering of the captured utterance, not WebKit.
            item = captures[key]
            assert (item['text'], item['lang']) == (text, tag)
            voice = item['voice']
            assert {'name': voice, 'lang': tag} in voices
            started = time.monotonic()
            data = media.render_voice(item['text'], voice=voice)
            seconds = time.monotonic() - started
        raw = Path(tmp) / 'voice.m4a'
        raw.write_bytes(data)
        out = OUT / (key + '.wav')
        subprocess.run(['ffmpeg', '-loglevel', 'error', '-i', str(raw), '-map_metadata', '-1',
                        '-ac', '1', '-ar', '16000', '-c:a', 'pcm_s16le', str(out)], check=True)
        results[key] = dict(path=path, voice=voice, seconds=round(seconds, 3),
                            sha256=hashlib.sha256(out.read_bytes()).hexdigest())
print(json.dumps(results, indent=2))
