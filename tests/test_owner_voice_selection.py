"""Local voice routing with synthetic speech and a private, fake Telegram transport."""
import base64
import json
from types import SimpleNamespace

import pytest

from alphonse.agent_v2 import owner_media as media
from alphonse.agent_v2.core.intelligence.simple_loop.owner_atomic_checkpoint import _decision_digest
from alphonse.agent_v2.core.intelligence.simple_loop.owner_telegram_handoff import (
    dispatch_telegram_reply, stage_telegram_reply,
)
from alphonse.agent_v2.core.intelligence.simple_loop.owner_telegram_listener import TelegramOwnerListener
from test_owner_telegram_handoff import ready
from test_owner_telegram_listener import Store
from test_owner_telegram_poller import setup


@pytest.fixture
def voices(monkeypatch):
    inventory = [
        {'name': 'Eddy', 'lang': 'es-MX'},
        {'name': 'Paulina (Spanish (Mexico))', 'lang': 'es-MX'},
        {'name': 'Monica', 'lang': 'es-ES'},
        {'name': 'Samantha (Enhanced)', 'lang': 'en-US'},
    ]
    monkeypatch.setattr(media, 'installed_voices', lambda: inventory)
    return inventory


def test_inventory_handles_names_with_spaces_and_deduplicates(monkeypatch):
    output = 'Paulina (Spanish (Mexico)) es_MX  # Hi\n' * 2 + 'Samantha (Enhanced)  en_US   # Hi\n'
    def run(args, **kwargs):
        assert args == ['/usr/bin/say', '-v', '?']
        return SimpleNamespace(stdout=output)
    monkeypatch.setattr(media.subprocess, 'run', run)
    assert media.installed_voices() == [
        {'name': 'Paulina (Spanish (Mexico))', 'lang': 'es-MX'},
        {'name': 'Samantha (Enhanced)', 'lang': 'en-US'}]


def test_matching_voices_only_and_stored_owner_choice(voices, tmp_path):
    path = setup(tmp_path).db_path
    assert media.select_voice(voices, 'es') == voices[1]['name']
    assert media.select_voice(voices, 'es-ES') == 'Monica'
    assert media.select_voice(voices, 'en-US', 'Eddy') == voices[3]['name']
    with pytest.raises(ValueError):
        media.select_voice(voices, 'ja')
    flags = dict(telegram_media=True, telegram_voice=True)
    choices = dict(es='Eddy', en='')
    saved = media.media_settings(path, values=dict(**flags, telegram_voices=choices), include_voices=True)
    assert saved['available_voices'] == voices and saved['telegram_voices'] == choices
    assert media.media_settings(path, values=flags)['telegram_voices'] == choices
    for bad in ({'es': 'Eddy'}, {'en': 'Eddy', 'es': ''}, {'en': '', 'es': '-f'}, ['en', 'es']):
        with pytest.raises(ValueError):
            media.media_settings(path, values=dict(**flags, telegram_voices=bad))
    voices.pop(0)
    assert media.select_voice(voices, 'es', choices['es']) == voices[0]['name']


def test_voice_preview_only_renders_a_fixed_sample(monkeypatch, voices):
    calls = []
    monkeypatch.setattr(media, 'render_voice', lambda text, voice: calls.append((voice, text)) or b'aac')
    assert media.preview_voice('es', 'Eddy') == {
        'mime_type': 'audio/mp4', 'data_base64': base64.b64encode(b'aac').decode()}
    with pytest.raises(ValueError):
        media.preview_voice('es', 'Samantha (Enhanced)')
    assert calls == [('Eddy', media._SAMPLES['es'])]


@pytest.mark.parametrize('language,expected', [
    ('es-mx', 'Eddy'), ('en', 'Samantha (Enhanced)'), ('fr', None)])
def test_reply_language_dispatches_once_with_matching_voice_or_text(
        ready, voices, monkeypatch, language, expected):
    queue, checkpoint, context = ready
    media.media_settings(queue.db_path, values=dict(
        telegram_media=True, telegram_voice=True, telegram_voices={'es': 'Eddy', 'en': ''}))
    with queue._connect() as conn:
        raw = json.loads(conn.execute('SELECT task_state_json FROM v2_task_checkpoints').fetchone()[0])
        raw['metadata']['owner_reply_language'] = dict(
            goal_sha256=_decision_digest(raw['goal']), reservation_id='model-selection', tag=language)
        conn.execute('UPDATE v2_task_checkpoints SET task_state_json=?', (json.dumps(raw),))
    stage_telegram_reply(checkpoint, context)
    calls = []
    monkeypatch.setattr(media, 'render_voice', lambda text, voice: voice.encode())
    listener = TelegramOwnerListener(queue, Store(queue.db_path), 'telegram-test')
    listener._revision = listener._record_revision(listener._current())
    def send(**payload):
        calls.append(payload)
        return '44'
    listener._poller = SimpleNamespace(client=SimpleNamespace(send_message=send, send_voice=send))
    assert dispatch_telegram_reply(checkpoint, context, send=listener.send_reply,
                                   prepare_send=listener.prepare_reply) == 'provider_accepted'
    payload, = calls
    assert payload['text'] == 'Hello from Alphonse'
    assert payload.get('audio') == (expected.encode() if expected else None)
