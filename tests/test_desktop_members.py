"""Real Unix sockets and disposable storage. Unit tests mark the simulated peer."""

from dataclasses import asdict
import json
import os
from pathlib import Path
import pwd
import subprocess
import socket
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest

from alphonse.agent_v2 import desktop_members
from alphonse.agent_v2.core.inference.models import InferenceResult, ModelProfile
from alphonse.agent_v2.core.inference.router import InferenceRouter
from alphonse.agent_v2.household_context import (
    HouseholdContextStore, HouseholdPerson, HouseholdProfile, MemberPreferences,
)
from alphonse.agent_v2.ipc import V2DaemonClient, V2DaemonServer
from alphonse.agent_v2.users import V2UserStore


class Provider:
    def __init__(self):
        self.requests = []
        self.before_reply = lambda: None
        self.section = "people"

    def generate_json(self, request):
        self.requests.append(request)
        if len(self.requests) == 1:
            value = {"kind": "tool", "tool_id": "native.household_context",
                     "arguments": {"section": self.section}, "text": None}
        else:
            self.before_reply()
            value = {"kind": "answer", "tool_id": None, "arguments": None, "text": "Paz, Miga."}
        return InferenceResult(json_value=value, raw_response=json.dumps(value),
                               usage={"input_tokens": 120, "output_tokens": 20})


@pytest.fixture
def fixture(tmp_path):
    users = V2UserStore(tmp_path / "household.db")
    owner = users.onboard(display_name="Private owner roster", users_root=tmp_path / "users")
    member = users.create_user(display_name="Member", user_id="member")
    other = users.create_user(display_name="Other", user_id="other")
    store = HouseholdContextStore(users)
    store.save_preferences(actor_user_id=owner.user_id, expected_revision=0,
                           preferences=MemberPreferences(address_name="Owner_private"))
    store.save_household(actor_user_id=owner.user_id, expected_revision=0,
                         profile=HouseholdProfile(interaction_defaults="Be concise.",
                                                  people=(HouseholdPerson("pet", "Miga", "pet"),)))
    provider = Provider()
    router = InferenceRouter(provider=provider, default_profile=ModelProfile("test", "fake", "offline"))
    runtime = SimpleNamespace(user_store=users, core=SimpleNamespace(inference=router))
    daemon = SimpleNamespace(runtime=runtime, experimental_owner_only=True)
    with TemporaryDirectory(prefix="m383-", dir="/tmp") as directory:
        server = V2DaemonServer(daemon, Path(directory) / "owner.sock", experimental_owner_ingress=True)
        server.members.path = Path(directory) / "members" / "v1.sock"
        server.start()
        admin = V2DaemonClient(server.socket_path, timeout_sec=10)
        client = V2DaemonClient(server.members.path, timeout_sec=10)

        def manage(action, **params):
            params.setdefault("user", owner.user_id)
            params.setdefault("member", member.user_id)
            return admin.request("desktop_member_access", action=action, **params)

        try:
            yield SimpleNamespace(**locals())
        finally:
            server.stop()
            assert server.wait_quiescent(5)


@pytest.fixture
def active(fixture, monkeypatch):
    # This fixture models only the member kernel credential and account
    # resolver. The admin connection and all handlers use real sockets.
    uid = os.getuid() + 101
    monkeypatch.setattr(desktop_members, "_uid", lambda login: uid)
    monkeypatch.setattr(fixture.server, "_peer_uid", lambda connection: uid)
    assert fixture.manage("grant", login="fixture")["status"] == "active"
    opened = fixture.client.request("member_open")
    assert opened["user"] == fixture.member.user_id
    fixture.identity = {key: opened[key] for key in ("session", "user")}
    fixture.uid = uid
    return fixture


def test_no_listener_by_default_and_no_owner_rebinding(fixture):
    f = fixture
    assert f.manage("status") == {"status": "unavailable"}
    for payload in ({"login": pwd.getpwuid(os.getuid()).pw_name}, {"login": "root"}, {"login": "nobody"},
                    {"user": f.member.user_id, "login": "fixture"},
                    {"member": f.owner.user_id, "login": "fixture"}):
        with pytest.raises(RuntimeError, match="member_access_unavailable"):
            f.manage("grant", **payload)
    assert not f.server.members.path.exists()
    with pytest.raises(RuntimeError):
        f.admin.request("member_open")
    assert f.admin.request("desktop_household_context", user=f.owner.user_id,
                           action="read_preferences")["value"]["address_name"] == "Owner_private"


def test_member_preferences_and_fresh_conversation_are_isolated(active):
    f = active
    assert f.client.request("member_status", **f.identity) == {"status": "active"}
    assert f.client.request("member_context", action="read_preferences", **f.identity)["status"] == "missing"
    preferences = asdict(MemberPreferences(address_name="Paz", language="es"))
    saved = f.client.request("member_context", action="save_preferences", preferences=preferences,
                             expected_revision=0, **f.identity)
    assert saved["revision"] == 1 and saved["value"] == preferences
    assert f.store.read_preferences(actor_user_id=f.owner.user_id).value.address_name == "Owner_private"
    with pytest.raises(RuntimeError, match="household_context_revision_conflict"):
        f.client.request("member_context", action="save_preferences", expected_revision=0,
                         preferences={**preferences, "address_name": "Replaced"}, **f.identity)
    reply = f.client.request("member_ask", prompt="¿Cómo se llama nuestra mascota?", **f.identity)
    assert reply == {"answer": "Paz, Miga."}
    first, second = f.provider.requests
    assert first.user == second.user == f.member.user_id
    assert "Miga" not in first.prompt and "Miga" in second.prompt
    for request in (first, second):
        assert "Paz" in request.prompt and "Be concise" in request.prompt
        for forbidden in ("Owner_private", "Private owner roster", "native.bash", "native.owner_gmail",
                          f.identity["session"], f.owner.user_id):
            assert forbidden not in request.prompt
    with f.users._connect() as db:
        row = db.execute("SELECT * FROM v2_member_turns").fetchone()
        assert row["user_id"] == f.member.user_id and row["status"] == "completed"
        assert json.loads(row["sources"])["preference_revision"] == 1
        assert "Paz" not in row["sources"] and "Miga" not in row["sources"]


def test_restrict_members_to_own_scope_and_never_dispatch_owner_methods(active):
    f = active
    for method, params in (
        ("member_context", {"action": "read_profile"}),
        ("member_context", {"action": "preview_preferences", "user": f.owner.user_id}),
        ("member_context", {"action": "read_preferences", "actor_user_id": "other"}),
        ("member_context", {"action": "save_preferences", "user": "other",
                            "preferences": asdict(MemberPreferences()), "expected_revision": 0}),
        ("member_ask", {"prompt": "hello", "user": f.owner.user_id}),
        ("member_ask", {"prompt": "hello", "session": "wrong"}),
        ("desktop_member_access", {"action": "grant"}), ("experimental_owner_ingress", {"prompt": "hello"}),
        ("desktop_poll", {}), ("stop", {}), ("member_open", {}),
    ):
        with pytest.raises(RuntimeError, match="member_access_unavailable"):
            f.client.request(method, **{**f.identity, **params})
    assert not f.provider.requests
    assert f.store.read_preferences(actor_user_id=f.other.user_id).status == "missing"
    with pytest.raises(RuntimeError):
        f.manage("grant", member="other", login="fixture")


@pytest.mark.parametrize("invalidate", ["expired", "rotate", "close", "inactive", "reactivate", "revoke",
                                       "owner_change", "uid_change", "reassign"])
def test_revoked_session_cannot_read_or_edit(active, invalidate, monkeypatch):
    f = active
    if invalidate == "expired":
        f.server.members._grants[f.uid].expires = 0
    elif invalidate == "rotate":
        assert f.client.request("member_open")["session"] != f.identity["session"]
    elif invalidate == "close":
        assert f.client.request("member_close", **f.identity)["status"] == "closed"
    elif invalidate in {"inactive", "reactivate"}:
        f.users.update_user("member", is_active=False)
        if invalidate == "reactivate":
            f.users.update_user("member", is_active=True)
    elif invalidate == "owner_change":
        f.users.update_user(f.owner.user_id, role="member")
    elif invalidate == "uid_change":
        monkeypatch.setattr(desktop_members, "_uid", lambda login: f.uid + 1)
    else:
        f.manage("revoke")
        if invalidate == "reassign":
            f.manage("grant", member="other", login="fixture")
            assert f.client.request("member_open")["user"] == "other"
    for action in ("read_preferences", "save_preferences"):
        values = {} if action == "read_preferences" else {
            "preferences": asdict(MemberPreferences(address_name="Stale")), "expected_revision": 0}
        with pytest.raises((RuntimeError, OSError, json.JSONDecodeError)):
            f.client.request("member_context", action=action, **values, **f.identity)
    with f.users._connect() as db:
        assert db.execute("SELECT count(*) FROM v2_member_context_preferences").fetchone()[0] == 1


@pytest.mark.parametrize("change", ["revoke", "session", "household", "inactive"])
def test_change_during_inference_withholds_answer(active, change):
    f = active
    def interrupt():
        if change == "revoke":
            f.manage("revoke")
        elif change == "session":
            f.client.request("member_open")
        elif change == "inactive":
            f.users.update_user("member", is_active=False)
        else:
            f.store.save_household(actor_user_id=f.owner.user_id, profile=HouseholdProfile(), expected_revision=1)
    f.provider.before_reply = interrupt
    with pytest.raises(RuntimeError, match="member_(access|answer)_unavailable") as exc:
        f.client.request("member_ask", prompt="Who lives here?", **f.identity)
    assert len(f.provider.requests) == 2 and "Miga" not in str(exc.value)


def test_roster_is_not_a_member_tool(active):
    active.provider.section = "roster"
    with pytest.raises(RuntimeError, match="member_answer_unavailable"):
        active.client.request("member_ask", prompt="List private accounts", **active.identity)
    assert all("Private owner roster" not in request.prompt for request in active.provider.requests)


def test_symbolic_listener_parent_denied(fixture, monkeypatch):
    monkeypatch.setattr(desktop_members, "_uid", lambda login: 740)
    fixture.server.members.path.parent.symlink_to(fixture.tmp_path)
    with pytest.raises(RuntimeError):
        fixture.manage("grant", login="fixture")
    assert not (fixture.tmp_path / "v1.sock").exists()


@pytest.mark.skipif(sys.platform != "linux" or os.getuid() != 0 or os.getenv("ALPHONSE_DISPOSABLE_UID_TEST") != "1",
                    reason="Requires isolated Linux container with root and a disposable fixturemember account")
def test_distinct_kernel_peer_on_disposable_linux(fixture):
    """No UID stubs. Drop the disposable client process to a separate OS identity."""
    f = fixture
    account = pwd.getpwnam("fixturemember")
    os.chmod(f.directory, 0o711)
    f.manage("grant", login=account.pw_name)
    script = """
import json, socket, sys
def send(method, **params):
    with socket.socket(socket.AF_UNIX) as peer:
        peer.settimeout(10)
        peer.connect(sys.argv[1])
        peer.sendall((json.dumps(dict(version=1, method=method, params=params, request_id='probe'))+'\\n').encode())
        response = json.loads(peer.makefile('rb').readline())
        assert response['ok'], response
        return response['result']
opened = send('member_open')
identity = {key:opened[key] for key in ('user','session')}
assert identity['user']=='member'
prefs = dict(address_name='Paz', language='es', accessibility='', communication='')
assert send('member_context', action='save_preferences', preferences=prefs, expected_revision=0, **identity)['revision']==1
assert send('member_ask', prompt='¿Cómo se llama nuestra mascota?', **identity)['answer']=='Paz, Miga.'
"""
    subprocess.run([sys.executable, "-I", "-c", script, str(f.server.members.path)], user=account.pw_uid,
                   group=account.pw_gid, extra_groups=(), cwd="/tmp", timeout=30, check=True)
    assert f.store.read_preferences(actor_user_id="member").value.address_name == "Paz"
    with pytest.raises((RuntimeError, OSError, json.JSONDecodeError)):
        f.client.request("member_open")


def test_expiry_inside_save_rolls_back(active, monkeypatch):
    f = active
    original = HouseholdContextStore.save_preferences
    def delayed(store, **kwargs):
        f.server.members._grants[f.uid].deadline = 0
        return original(store, **kwargs)
    monkeypatch.setattr(HouseholdContextStore, "save_preferences", delayed)
    with pytest.raises(RuntimeError, match="member_access_unavailable"):
        f.client.request("member_context", action="save_preferences",
                         preferences=asdict(MemberPreferences(address_name="Stale")), expected_revision=0, **f.identity)
    assert f.store.read_preferences(actor_user_id="member").status == "missing"


def test_member_cannot_borrow_another_peer_session(active, monkeypatch):
    f = active
    monkeypatch.setattr(f.server, "_peer_uid", lambda connection: f.uid + 1)
    with socket.socket(socket.AF_UNIX) as client:
        client.settimeout(2)
        client.connect(str(f.server.members.path))
        try:
            client.sendall((json.dumps(dict(version=1, request_id="other", method="member_context",
                                           params={**f.identity, "action": "read_preferences"})) + "\n").encode())
            assert client.recv(4096) == b""
        except (BrokenPipeError, ConnectionResetError):
            pass


def test_only_own_legacy_preference_is_visible(active):
    f = active
    f.users.profile_path(f.owner.user_id).write_text("private owner", encoding="utf-8")
    f.users.profile_path("other").write_text("private other", encoding="utf-8")
    f.users.profile_path("member").write_text("own text", encoding="utf-8")
    result = f.client.request("member_context", action="preview_preferences", **f.identity)
    assert "own text" in str(result) and "private" not in str(result)


def test_noninteractive_service_login_rejected(monkeypatch):
    account = SimpleNamespace(pw_uid=9001, pw_name="bot", pw_shell="/usr/bin/false")
    monkeypatch.setattr(pwd, "getpwnam", lambda login: account)
    monkeypatch.setattr(pwd, "getpwuid", lambda uid: account)
    with pytest.raises(PermissionError):
        desktop_members._uid("bot")


def test_public_database_directory_blocks_grant_and_invalidates_reads(active, monkeypatch):
    f = active
    assert desktop_members._private_database(f.users.db_path)
    # Use a temporary tree under /tmp, independent of a private home folder.
    with TemporaryDirectory(dir="/tmp") as directory:
        db = Path(directory) / "synthetic.db"
        db.touch(mode=0o600)
        os.chmod(directory, 0o755)
        assert not desktop_members._private_database(db)
    monkeypatch.setattr(desktop_members, "_private_database", lambda path: False)
    with pytest.raises(RuntimeError, match="member_access_unavailable"):
        f.client.request("member_context", action="read_preferences", **f.identity)
    with pytest.raises(RuntimeError, match="member_private_storage_required"):
        f.manage("grant", login="fixture")
