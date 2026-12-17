"""Temporary owner daemon with real timer and reminder IPC for the Dojo."""
from contextlib import contextmanager
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

from alphonse.agent_v2.evaluation import owner_gym_smoke as gym


@contextmanager
def fixture(provider=None):
    with tempfile.TemporaryDirectory(prefix='timer-', dir='/tmp') as tmp:
        root = Path(tmp).resolve()
        path, sock = root / 'dojo.sqlite', root / 'dojo.sock'
        env = {k: v for k, v in os.environ.items() if not k.startswith('ALPHONSE_')}
        env.update(ALPHONSE_V2_DB_PATH=str(path), ALPHONSE_V2_SOCKET_PATH=str(sock))
        with patch.dict(os.environ, env, clear=True), patch.object(Path, 'home', classmethod(lambda cls: root)):
            users = gym.V2UserStore(path)
            owner = users.onboard(display_name='Fixture Owner', users_root=root / 'users')
            users.set_timezone('America/Mexico_City', owner.user_id)
            queue = gym.SQLiteMessageQueue(path, experimental_claim_fencing=True)
            tools = gym.InMemoryToolRegistry()
            tools.register(gym.build_search_memory_tool_definition())
            tools.register(gym.build_read_memory_source_tool_definition())
            router = gym.InferenceRouter(provider=provider or gym.ScriptedProvider(),
                default_profile=gym.ModelProfile('test', 'offline', 'timers'))
            host = gym.build_runtime_host(user_store=users, messages=queue,
                question_store=gym.SQLiteQuestionStore(path), conversation_store=gym.SQLiteConversationStore(path),
                outbox=gym.SQLiteOutboundStore(path), tools=tools, inference=router,
                coding_skill_service=object(), experimental_owner_read=True,
                owner_selected_draft_sink=lambda *_: None)
            daemon = gym.V2Daemon(host, daemon_id='timers', experimental_owner_only=True)
            daemon.ipc = gym.V2DaemonServer(daemon, socket_path=sock)
            daemon.start()
            try:
                yield gym.V2DaemonClient(sock), daemon
            finally:
                daemon.stop()
