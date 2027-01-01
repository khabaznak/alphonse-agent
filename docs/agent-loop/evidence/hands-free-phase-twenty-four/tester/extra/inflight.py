"""A timed-out first turn can invite a retry without duplicating an action."""
import time

from alphonse.agent_v2.core.inference.models import ModelProfile
from alphonse.agent_v2.core.inference.openai_codex import OpenAICodexProviderConfig
from alphonse.agent_v2.core.inference.router import InferenceRouter
from alphonse.agent_v2.evaluation import dojo_telegram_reminder as dojo
from alphonse.agent_v2.evaluation.dojo_reminder_clarification import Owner
from alphonse.agent_v2.evaluation.dojo_reminder_history import _wait


def test_private_planner_timeout_before_dispatch(monkeypatch):
    calls = []

    class Offline:
        config = OpenAICodexProviderConfig()
        supports_image_input = False

        def generate_json(self, request):
            calls.append(request.metadata.get('owner_reasoning_review'))
            if len(calls)==1:
                fake.offer('Correction, use the garden hose instead in fifteen minutes.')
                deadline=time.monotonic()+6
                while time.monotonic()<deadline:
                    with queue._connect() as conn:
                        if conn.execute('SELECT count(*) FROM v2_owner_telegram_ingress').fetchone()[0]==2:
                            break
                    time.sleep(.04)
                else:raise AssertionError('second turn unseen')
            raise ValueError('openai_codex_timeout')

    router = InferenceRouter(provider=Offline(), default_profile=ModelProfile('test', 'local', 'offline'))
    monkeypatch.setattr(dojo, 'build_inference_router_from_settings', lambda _: router)
    goal = 'In twenty minutes set a separate reminder to water the orchids.'
    with dojo.telegram_session('offline', lambda _: None, prompt=goal, zone='UTC',
                               transport=Owner) as (queue, user, _, daemon, fake):
        daemon.start()
        try:
            fake.offer(goal)
            receipts, records = _wait(queue, user, time.monotonic()+20, 2, 0)
        finally:
            daemon.stop()
        assert calls == [None,None] and not records and not fake.commits
        print(receipts, fake.sent)
        assert receipts=={'1':'101','2':'102'}
        before,after=fake.sent
        assert 'resend' not in before['text']
        assert 'resend' in after['text']
