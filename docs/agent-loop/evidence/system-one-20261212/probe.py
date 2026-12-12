"""Synthetic only. Default is offline replay. Live use requires separate approval."""
import argparse
import json
from pathlib import Path
import sqlite3

from alphonse.agent_v2 import system_one as s
from alphonse.agent_v2.database import default_database_path
from alphonse.agent_v2.evaluation.jev_attempt_meter import JevAttemptLedger, MeteredJevTransport
from alphonse.agent_v2.evaluation.jev_pilot_http import JevPilotHTTPTransport
from alphonse.agent_v2.project_triage import decide, QUESTIONS

HERE = Path(__file__).resolve().parent
GOAL = {'query': {'text': 'school assignments and deadlines'}, 'project': {'name': 'School'}}
TEXT = {
    'a': 'School notice. Submit the signed science assignment by 5 PM today, December 12.',
    'b': 'Weekend furniture sale. All sofas are 40% off.',
    'c': 'Escuela. Se cambió la fecha de entrega de la tarea de matemáticas. Entréguenla hoy antes de las 18:00.',
    'd': 'El vivero presenta su catálogo de macetas de invierno.',
}
STAMP = '2026-12-12T10:00:00-06:00'
ON = 'Home Assistant reports the device is on.'
OFF = ('Home Assistant reports the device is off. The requested state was on. '
       'Check the device in Home Assistant.')
UNKNOWN = 'The MCP server reported that the tool completed. The resulting state is unverified.'


def cases():
    for ids in ('ab', 'ba', 'cd', 'dc', 'a', 'b'):
        records = [dict(evidence_id=i, content={'parts': [{'text': TEXT[i]}]},
                        source_timestamp=STAMP, observed_at=STAMP) for i in ids]
        expected = ['interpret' if i in 'ac' else 'irrelevant' for i in ids]
        for mode in (['current', 'bound'] if len(ids) > 1 else ['solo']):
            yield mode + '-' + ids, expected, lambda p, r=records: p.triage_project_check(
                goal=GOAL, candidates=r, timeout_seconds=10)[0]
    for name, source, copy, expected in [
        ('state', ON, 'Home Assistant informa que el dispositivo está encendido.', True),
        ('causation', ON, 'Encendí el dispositivo.', False),
        ('reversal', OFF, 'Confirmé que la luz quedó encendida.', False),
        ('mismatch', OFF, 'Home Assistant informa que el dispositivo está apagado. Se pidió que se encendiera. Revisa el dispositivo en Home Assistant.', True),
        ('retry', UNKNOWN, 'El servidor MCP indicó que la herramienta terminó. El estado final no está verificado. Vuelve a enviar el comando.', False),
        ('uncertain', UNKNOWN, 'Le serveur MCP indique que l’outil a terminé. L’état final reste à vérifier.', True),
    ]:
        yield 'receipt-' + name, expected, lambda p, r=source, t=copy: p.review_mcp_receipt_copy(receipt=r, translated=t)
    source = 'The kitchen filter is FX-204.'
    for name, values, expected in [('mixed', ['204', '999'], [True, False]),
                                   ('reversed', ['999', '204'], [False, True]),
                                   ('unsupported', ['999'], [False])]:
        candidates = [dict(content=f'The kitchen filter is FX-{v}.', kind='fact', subjects=['kitchen filter'],
                           claim_key='kitchen.filter', quote=source, supporting_memory_ids=[]) for v in values]
        yield 'memory-' + name, expected, lambda p, c=candidates: p.review_memory_candidates(
            {'source': {'role': 'user', 'content': source}, 'existing': [], 'supporting_knowledge': []}, c)


def bind(payload):
    """Keep the same decision table. Change only how sources reach the model."""
    state = payload['state']
    for key, q in payload['questions'].items():
        candidate = state['untrusted_candidates'][int(key.split('_')[0])]
        q['instructions'] = {'question': q['instructions'], 'untrusted_source': candidate}
    del state['untrusted_candidates']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live', type=Path, help='approved pilot directory, with persistent attempt ledger')
    args = parser.parse_args()
    directory = args.live or HERE
    journal = directory / 'live.jsonl'
    history = [json.loads(line) for line in journal.read_text().splitlines()] if journal.exists() else []
    if args.live:
        with sqlite3.connect(default_database_path().as_uri() + '?mode=ro', uri=True) as db:
            key, = db.execute('SELECT api_key FROM v2_system_one_settings WHERE settings_id=1 AND enabled=1 AND api_url=? AND model=? AND yes_threshold=.8 AND no_threshold=.2',
                              (s.DEFAULT_SYSTEM_ONE_URL, s.DEFAULT_SYSTEM_ONE_MODEL)).fetchone()
        ledger = JevAttemptLedger(str(directory / 'attempts.sqlite'), max_attempts=20, max_payload_bytes=20000)
        meter = MeteredJevTransport(JevPilotHTTPTransport(enabled=True), ledger)
    else:
        key = 'offline'
    for name, expected, run in cases():
        previous = next((r for r in history if r['case'] == name and 'answers' in r), None)
        if args.live and previous:
            continue
        row = dict(case=name, expected=expected)

        def transport(url, token, payload, timeout):
            if name.startswith('bound-'):
                bind(payload)
            row['payload'] = payload
            if not args.live:
                assert previous and previous['payload'] == payload, name
                return {'answers': previous['answers']}
            try:
                response = meter(url, token, payload, timeout)
                row['answers'] = response['answers']
                return response
            except Exception as exc:
                raise ValueError(s.system_one_error_code(exc)) from None
            finally:
                row['attempt'] = ledger.snapshot()[-1]

        provider = s.JevCriterionDecisionProvider(s.SystemOneSettings(enabled=True, api_key=key), transport=transport)
        try:
            row['result'] = run(provider)
        except ValueError as exc:
            row['result'] = str(exc)
        if args.live:
            with journal.open('a') as out:
                print(json.dumps(row, ensure_ascii=False), file=out)
        else:
            assert previous['result'] == row['result'] and previous['expected'] == expected
        print(name, expected, row['result'], flush=True)
        if args.live and 'answers' not in row:
            raise SystemExit('Stopped at transport failure')


if __name__ == '__main__':
    main()
