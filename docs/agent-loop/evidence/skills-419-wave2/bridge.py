"""Launch a disposable daemon for the Desktop fixture. JSON lines on stdin/stdout.

Expose timerBridge(method, params) to the fixture. Send one {method, params}
per line and resolve with the matching result (reject an error).
"""
import json
import sys

from alphonse.agent_v2.evaluation.owner_timer_fixture import fixture


if __name__ == '__main__':
    with fixture() as (client, _):
        for line in sys.stdin:
            try:
                packet = json.loads(line)
                method = packet['method']
                if not method.startswith(('owner_timer_', 'owner_reminder_')):
                    raise ValueError('fixture_method_denied')
                reply = {'result': client.request(method, **(packet.get('params') or {}))}
            except Exception as error:
                reply = {'error': str(error)}
            print(json.dumps(reply), flush=True)
