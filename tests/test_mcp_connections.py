"""Disposable Home Assistant-style protocol fixture and managed read receipts."""
from __future__ import annotations

import base64
from copy import deepcopy
from errno import EACCES, EPERM
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
from types import SimpleNamespace
from urllib.parse import parse_qs, urlencode, urlsplit
from urllib.request import ProxyHandler, build_opener

import pytest

from alphonse.agent_v2.database import connect_database
from alphonse.agent_v2.integrations.credentials import CredentialError
from alphonse.agent_v2.integrations.mcp_client import MODERN_VERSION, HttpResult, McpClient, McpError, canonical_url
from alphonse.agent_v2.integrations.mcp_management import McpManagement
from alphonse.agent_v2.integrations.store import SQLiteIntegrationStore
from alphonse.agent_v2.ipc import PROTOCOL_VERSION, V2DaemonClient, V2DaemonServer
from alphonse.agent_v2.users import V2UserStore

ORIGIN = "http://homeassistant.local:8123"
ENDPOINT = ORIGIN + "/api/mcp"
READ = "homeassistant__GetLiveContext"
WRITE = "homeassistant__HassTurnOn"
WRITE_ARGUMENTS = {"name": "Synthetic porch light"}
UNSUPPORTED = "unsupported_schema"


class HomeFixture:
    """Independent fake provider observations; only a synthetic sensor is read."""
    def __init__(self):
        self.origin = ORIGIN
        self.authorization = None
        self.calls = []
        self.intents = []
        self.auth_required = True
        self.metadata_resource = ORIGIN
        self.changed = False
        self.token_revoked = False
        self.access_token = "disposable-access-token"
        self.omit_discovery = False
        self.legacy = False
        self.sensor = "Porch light sensor: clear"
        self.context_tool_name = READ
        self.lamp_on = False
        self.write_schema_changed = False
        self.lose_write_response = False

    def open_browser(self, value):
        self.authorization = parse_qs(urlsplit(value).query)
        assert urlsplit(value)._replace(query="", fragment="").geturl() == self.origin + "/auth/authorize"
        return True

    def request(self, method, url, *, headers=None, body=None, deadline, guard=None, rpc_id=None):
        if guard:
            guard()
        assert url.startswith(self.origin + "/")
        path = urlsplit(url).path
        if method == "GET":
            if path == "/.well-known/oauth-protected-resource":
                return HttpResult(200, {}, {"resource": self.metadata_resource, "authorization_servers": [self.origin]})
            if path == "/.well-known/oauth-protected-resource/api/mcp":
                return HttpResult(404, {}, None)
            if path == "/.well-known/oauth-authorization-server":
                return HttpResult(200, {}, {
                    "issuer": self.origin, "authorization_endpoint": "/auth/authorize", "token_endpoint": "/auth/token",
                    "code_challenge_methods_supported": ["S256"],
                    "token_endpoint_auth_methods_supported": ["none"],
                })
            pytest.fail(f"Unexpected metadata route {path}")
        if path == "/auth/token":
            params = parse_qs(body.decode())
            self.intents.append(params["grant_type"][0])
            if params["grant_type"] == ["authorization_code"]:
                challenge = base64.urlsafe_b64encode(hashlib.sha256(params["code_verifier"][0].encode()).digest())
                assert [challenge.decode().rstrip("=")] == self.authorization["code_challenge"]
                assert params["redirect_uri"] == self.authorization["redirect_uri"]
                redirect = urlsplit(params["redirect_uri"][0])
                assert params["client_id"] == self.authorization["client_id"] == [f"http://{redirect.netloc}/"]
                assert params["resource"] == [self.origin]
                assert params["code"] == ["disposable-auth-code"]
            else:
                assert params["grant_type"] == ["refresh_token"]
                assert params["refresh_token"] == ["disposable-refresh-token"]
            return HttpResult(200, {}, {"access_token": "disposable-access-token",
                                       "token_type": "Bearer", "expires_in": 1200,
                                       "refresh_token": "disposable-refresh-token"})
        if path == "/api/mcp/assist":
            return HttpResult(404, {}, None)
        assert url == self.origin + "/api/mcp"
        if self.auth_required and ((headers or {}).get("Authorization") != f"Bearer {self.access_token}"
                                   or self.token_revoked):
            return HttpResult(401, {"www-authenticate": "Bearer"}, None)
        request = json.loads(body)
        if self.legacy and request["method"] != "server/discover":
            assert "Mcp-Method" not in headers
            if request["method"] == "initialize":
                assert "MCP-Protocol-Version" not in headers
                result = {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {"experimental": {}, "prompts": {"listChanged": False}, "tools": {"listChanged": False}},
                    "serverInfo": {"name": "home-assistant", "version": "1.14.1"},
                }
                return HttpResult(200, {}, {"jsonrpc": "2.0", "id": request["id"], "result": result})
            assert headers["MCP-Protocol-Version"] == "2025-03-26"
            if request["method"] == "notifications/initialized":
                assert "id" not in request
                return HttpResult(202, {}, None)
        else:
            assert headers["MCP-Protocol-Version"] == MODERN_VERSION
            assert headers["Mcp-Method"] == request["method"]
            assert request["params"]["_meta"]["io.modelcontextprotocol/protocolVersion"] == MODERN_VERSION
        if request["method"] == "server/discover":
            if self.legacy:
                return HttpResult(200, {}, {
                    "jsonrpc": "2.0", "id": request["id"],
                    "error": {"code": -32602, "message": "Invalid request parameters", "data": ""},
                })
            if self.omit_discovery:
                return HttpResult(200, {}, {
                    "jsonrpc": "2.0", "id": request["id"], "error": {"code": -32601, "message": "Method not found"},
                })
            result = {"serverInfo": {"name": "home-assistant", "title": "Home Assistant"}, "capabilities": {"tools": {}}}
        elif request["method"] == "tools/list":
            result = {"tools": [
                {"name": self.context_tool_name, "title": "Get live context", "description": "Read exposed entities.",
                 "inputSchema": {"type": "object", "properties": {}},
                 "annotations": {"readOnlyHint": not self.changed}},
                {"name": WRITE, "title": "Turn on light", "inputSchema": {"type": "object",
                 "properties": {"name": {"type": "string", "minLength": 2 if self.write_schema_changed else 1}},
                 "required": ["name"], "additionalProperties": False}},
                {"name": UNSUPPORTED, "inputSchema": {"type": "object", "$ref": "https://fixture.test/schema"}},
            ]}
        elif request["method"] == "tools/call":
            self.calls.append((request["params"]["name"], request["params"]["arguments"]))
            if request["params"]["name"] == WRITE:
                assert request["params"]["arguments"] == WRITE_ARGUMENTS
                self.lamp_on = True
                if self.lose_write_response:
                    raise McpError("mcp_endpoint_unreachable")
                result = {"content": [], "isError": False}
            else:
                assert request["params"]["name"] == self.context_tool_name
                assert request["params"]["arguments"] == {}
                result = {"content": [{"type": "text", "text": self.sensor}], "isError": False}
        else:
            pytest.fail("Unexpected RPC")
        return HttpResult(200, {}, {"jsonrpc": "2.0", "id": request["id"], "result": result})


class CallbackFixture:
    def __init__(self, complete):
        self.complete = complete

    def listen(self):
        return "http://127.0.0.1:9991/mcp/oauth/callback"

    def stop(self):
        pass

    def wait_quiescent(self, timeout=None):
        return True


@pytest.fixture
def mcp(tmp_path, secure_vault, monkeypatch):
    monkeypatch.delenv("ALPHONSE_MCP_OAUTH_CLIENT_ID", raising=False)
    path = tmp_path / "connections.sqlite"
    users = V2UserStore(path)
    users.onboard(display_name="Owner", user_id="owner", users_root=tmp_path / "profiles")
    users.create_user(display_name="Member", user_id="member")
    store = SQLiteIntegrationStore(path, credential_vault=secure_vault)
    home = HomeFixture()
    management = McpManagement(store, users, http=home, browser=home.open_browser, callback_factory=CallbackFixture)
    return SimpleNamespace(service=management, home=home, store=store, users=users, path=path)


def _connect(mcp):
    service, home = mcp.service, mcp.home
    draft = service.prepare("owner", endpoint=ENDPOINT)
    if draft["stage"] == "signin":
        service.open_signin("owner", draft_id=draft["id"])
        state, = home.authorization["state"]
        assert service._callback.complete("wrong-state", "disposable-auth-code") is False
        assert service._callback.complete(state, "disposable-auth-code") is True
        assert service._callback.complete(state, "disposable-auth-code") is False
    return service.commit("owner", draft_id=draft["id"], tool_names=[READ])


def test_home_assistant_oauth_scope_setup_read_and_revoke(mcp):
    service, home = mcp.service, mcp.home
    draft = service.prepare("owner", endpoint=ENDPOINT)
    assert draft["stage"] == "signin"
    assert draft["auth"] == "oauth"
    assert "authorization_url" not in draft
    assert not service.list("owner")["servers"]
    with pytest.raises(PermissionError, match="mcp_admin_required"):
        service.open_signin("member", draft_id=draft["id"])

    service.open_signin("owner", draft_id=draft["id"])
    state, = home.authorization["state"]
    assert service._callback.complete(state, None) is False
    assert service.status("owner", draft_id=draft["id"])["error"] == "mcp_signin_cancelled"
    assert not service.list("owner")["servers"]
    service.cancel("owner", draft_id=draft["id"])
    connected = _connect(mcp)
    assert connected["name"] == "Home Assistant"
    assert connected["status"] == "connected" and connected["auth"] == "oauth"
    assert connected["tools"][0]["read_only"] and not connected["tools"][1]["read_only"]
    assert "disposable-" not in json.dumps(connected)
    with pytest.raises(McpError, match="mcp_draft_expired"):
        service.status("owner", draft_id=draft["id"])

    request = dict(server_id=connected["id"], revision=connected["revision"], tool_name=READ, arguments={})
    assert service.available_reads("owner")[0]["name"] == READ
    connection = connect_database(mcp.path)
    try:
        connection.execute("BEGIN IMMEDIATE")
        assert service.valid_read_grant_locked(connection, "owner", server_id=connected["id"],
                                               revision=connected["revision"], tool_name=READ)
        assert not service.valid_read_grant_locked(connection, "member", server_id=connected["id"],
                                                   revision=connected["revision"], tool_name=READ)
    finally:
        connection.close()
    assert service.call_read("owner", **request) == {"content": [home.sensor]}
    with pytest.raises(PermissionError, match="mcp_tool_not_allowed"):
        service.call_read("owner", **{**request, "tool_name": WRITE})
    with pytest.raises(McpError, match="mcp_tool_selection_invalid"):
        service.change("owner", "update_tools", server_id=connected["id"],
                       revision=connected["revision"], tool_names=[UNSUPPORTED])
    paused = service.change("owner", "pause", server_id=connected["id"], revision=connected["revision"])
    assert not service.valid_read_grant("owner", server_id=paused["id"], revision=paused["revision"], tool_name=READ)
    assert home.calls == [(READ, {})]
    removed = service.change("owner", "remove", server_id=paused["id"], revision=paused["revision"])
    assert removed == {"removed": True, "credential_cleanup_pending": False}
    assert service.list("owner") == {"servers": []}


def test_restart_and_catalog_drift_requires_new_review(mcp):
    mcp.home.auth_required = False
    connected = _connect(mcp)
    service = McpManagement(mcp.store, mcp.users, http=mcp.home, callback_factory=CallbackFixture)
    assert service.list("owner")["servers"] == [connected]
    with pytest.raises(McpError, match="mcp_endpoint_already_added"):
        service.prepare("owner", endpoint=ENDPOINT)
    assert service.available_reads("owner")[0]["input_schema"]["type"] == "object"
    mcp.home.changed = True
    with pytest.raises(McpError, match="mcp_tool_changed"):
        service.call_read("owner", server_id=connected["id"], revision=connected["revision"], tool_name=READ, arguments={})
    row, = service.list("owner")["servers"]
    assert row["status"] == "reconnect_required"
    assert not mcp.home.calls
    assert not service.available_reads("owner")
    draft = service.prepare("owner", endpoint=ENDPOINT, server_id=connected["id"])
    assert draft["enabled_tools"] == []
    reviewed = service.commit("owner", draft_id=draft["id"], tool_names=[READ])
    assert reviewed["enabled_tools"] == [READ]
    assert not service.available_reads("owner")
    assert [tool["name"] for tool in service.available_writes("owner")] == [READ]


def test_telegram_scope_requires_explicit_approval_and_survives_restart(mcp):
    service, home = mcp.service, mcp.home
    home.auth_required = False
    connected = _connect(mcp)
    assert connected["telegram_tool_names"] == []
    assert service.available_reads("owner") and not service.available_reads("owner", telegram=True)
    identity = {"server_id": connected["id"], "revision": connected["revision"]}
    with pytest.raises(PermissionError, match="mcp_tool_not_allowed"):
        service.call_read("owner", **identity, tool_name=READ, arguments={}, telegram=True)
    with pytest.raises(PermissionError, match="mcp_admin_required"):
        service.change("member", "telegram_tools", **identity, tool_names=[READ])
    with pytest.raises(McpError, match="mcp_tool_selection_invalid"):
        service.change("owner", "telegram_tools", **identity, tool_names=[WRITE])
    assert not home.calls

    approved = service.change("owner", "update_tools", **identity, tool_names=[READ, WRITE])
    granted = service.change("owner", "telegram_tools", server_id=approved["id"],
                             revision=approved["revision"], tool_names=[WRITE])
    service = McpManagement(mcp.store, mcp.users, http=home, callback_factory=CallbackFixture)
    assert service.list("owner") == {"servers": [granted]}
    assert not service.available_reads("owner", telegram=True)
    assert [tool["name"] for tool in service.available_writes("owner", telegram=True)] == [WRITE]
    identity["revision"] = granted["revision"]
    assert service.read_control_context("owner", **identity, guard=lambda: None, telegram=True) is None
    assert service.call_write("owner", **identity, tool_name=WRITE, arguments=WRITE_ARGUMENTS,
                              guard=lambda: None, telegram=True) == {}
    assert home.lamp_on and home.calls == [(WRITE, WRITE_ARGUMENTS)]
    with connect_database(mcp.path) as connection:
        connection.execute("BEGIN IMMEDIATE")
        assert service.valid_write_grant_locked(connection, "owner", **identity, tool_name=WRITE, telegram=True)
        assert not service.valid_read_grant_locked(connection, "owner", **identity, tool_name=READ, telegram=True)

    draft = service.prepare("owner", endpoint=ENDPOINT, server_id=granted["id"])
    refreshed = service.commit("owner", draft_id=draft["id"], tool_names=[READ, WRITE])
    assert refreshed["telegram_tool_names"] == [WRITE]
    assert not service.valid_write_grant("owner", **identity, tool_name=WRITE, telegram=True)
    identity["revision"] = refreshed["revision"]
    revoked = service.change("owner", "update_tools", **identity, tool_names=[READ])
    assert revoked["telegram_tool_names"] == []
    assert not service.valid_write_grant("owner", **identity, tool_name=WRITE, telegram=True)
    reenabled = service.change("owner", "update_tools", server_id=revoked["id"],
                               revision=revoked["revision"], tool_names=[READ, WRITE])
    assert not service.valid_write_grant("owner", server_id=reenabled["id"], revision=reenabled["revision"],
                                         tool_name=WRITE, telegram=True)
    assert home.calls == [(WRITE, WRITE_ARGUMENTS)]


def test_existing_mcp_catalog_migrates_without_granting_telegram(mcp):
    mcp.home.auth_required = False
    connected = _connect(mcp)
    with connect_database(mcp.path) as connection:
        connection.execute("ALTER TABLE v2_mcp_servers DROP COLUMN telegram_tools_json")
    service = McpManagement(mcp.store, mcp.users, http=mcp.home, callback_factory=CallbackFixture)
    assert service.list("owner") == {"servers": [connected]}
    assert service.available_reads("owner") and not service.available_reads("owner", telegram=True)


def test_telegram_reconnect_preserves_diagnostic_only_until_review(mcp):
    service, home = mcp.service, mcp.home
    draft = service.prepare("owner", endpoint=ENDPOINT, bearer_token=home.access_token)
    connected = service.commit("owner", draft_id=draft["id"], tool_names=[READ, WRITE])
    granted = service.change("owner", "telegram_tools", server_id=connected["id"],
                             revision=connected["revision"], tool_names=[WRITE])
    identity = {"server_id": granted["id"], "revision": granted["revision"], "tool_name": WRITE}
    home.token_revoked = True
    with pytest.raises(McpError) as caught:
        service.call_write("owner", **identity, arguments=WRITE_ARGUMENTS, guard=lambda: None, telegram=True)
    assert caught.value.reconnect_required
    assert not service.available_writes("owner", telegram=True)
    assert not service.valid_write_grant("owner", **identity, telegram=True)
    assert service.valid_reconnect_receipt("owner", **identity, telegram=True)
    assert not home.calls

    home.token_revoked = False
    draft = service.prepare("owner", endpoint=ENDPOINT, server_id=granted["id"], bearer_token=home.access_token)
    renewed = service.commit("owner", draft_id=draft["id"], tool_names=[READ, WRITE])
    assert renewed["telegram_tool_names"] == []
    assert not service.valid_reconnect_receipt("owner", **identity, telegram=True)
    assert service.available_writes("owner") and not service.available_writes("owner", telegram=True)


def test_unannotated_tool_requires_individual_grant_and_unchanged_schema(mcp):
    service, home = mcp.service, mcp.home
    draft = service.prepare("owner", endpoint=ENDPOINT, bearer_token=home.access_token)
    catalog = {tool["name"]: tool for tool in draft["tools"]}
    assert draft["enabled_tools"] == []
    assert not catalog[WRITE]["read_only"] and catalog[WRITE]["selectable"]
    assert not catalog[UNSUPPORTED]["selectable"]
    server = service.commit("owner", draft_id=draft["id"], tool_names=[WRITE])
    values = dict(server_id=server["id"], revision=server["revision"], tool_name=WRITE, arguments=WRITE_ARGUMENTS)
    assert not service.available_reads("owner") and not home.calls
    with pytest.raises(PermissionError, match="mcp_admin_required"):
        service.call_write("member", **values, guard=lambda: None)
    with pytest.raises(PermissionError, match="mcp_tool_not_allowed"):
        service.call_write("owner", **{**values, "tool_name": READ}, guard=lambda: None)
    with pytest.raises(McpError, match="mcp_tool_arguments_invalid"):
        service.call_write("owner", **{**values, "arguments": {}}, guard=lambda: None)
    def cancel():
        raise PermissionError("cancelled")

    with pytest.raises(PermissionError, match="^cancelled$"):
        service.call_write("owner", **values, guard=cancel)
    assert not home.calls
    assert service.call_write("owner", **values, guard=lambda: None) == {}
    assert home.lamp_on and home.calls == [(WRITE, WRITE_ARGUMENTS)]
    draft = service.prepare("owner", endpoint=ENDPOINT, server_id=server["id"], bearer_token=home.access_token)
    assert draft["enabled_tools"] == [WRITE]
    service.cancel("owner", draft_id=draft["id"])

    home.write_schema_changed = True
    with pytest.raises(McpError, match="mcp_tool_changed"):
        service.call_write("owner", **values, guard=lambda: None)
    assert home.calls == [(WRITE, WRITE_ARGUMENTS)]
    assert not service.available_writes("owner")
    redraft = service.prepare("owner", endpoint=ENDPOINT, server_id=server["id"], bearer_token=home.access_token)
    assert redraft["enabled_tools"] == []
    renewed = service.commit("owner", draft_id=redraft["id"], tool_names=[WRITE])
    revoked = service.change("owner", "update_tools", server_id=renewed["id"], revision=renewed["revision"], tool_names=[])
    assert revoked["enabled_tools"] == []
    with pytest.raises(PermissionError, match="mcp_tool_not_allowed"):
        service.call_write("owner", **{**values, "revision": revoked["revision"]}, guard=lambda: None)
    assert home.calls == [(WRITE, WRITE_ARGUMENTS)]


def test_oauth_origin_and_actor_denied_before_any_credential_request(mcp):
    mcp.home.metadata_resource = "https://elsewhere.example"
    with pytest.raises(McpError, match="mcp_authorization_unsupported"):
        mcp.service.prepare("owner", endpoint=ENDPOINT)
    with pytest.raises(PermissionError, match="mcp_admin_required"):
        mcp.service.prepare("member", endpoint=ENDPOINT)
    assert not mcp.home.calls and not mcp.home.intents


def test_bearer_token_replacement_preserves_scope_and_pause(mcp):
    home, service = mcp.home, mcp.service
    home.access_token = "fixture-manual-token"
    draft = service.prepare("owner", endpoint=ENDPOINT, bearer_token=home.access_token)
    assert draft["auth"] == "bearer" and draft["stage"] == "review" and not draft["enabled_tools"]
    assert home.access_token not in json.dumps(draft)
    assert service.list("owner") == {"servers": []}
    linked = service.commit("owner", draft_id=draft["id"], tool_names=[READ])
    assert linked["auth"] == "bearer" and home.access_token not in json.dumps(linked)
    with connect_database(mcp.path) as connection:
        old = connection.execute("SELECT * FROM v2_mcp_servers").fetchone()
    vault = mcp.store.credential_vault
    assert home.access_token not in repr(dict(old))
    assert vault.get(old["credential_ref"], linked["id"], old["credential_generation"]) == {
        "access_token": home.access_token,
    }

    service = McpManagement(mcp.store, mcp.users, http=home, callback_factory=CallbackFixture)
    request = {"server_id": linked["id"], "revision": linked["revision"], "tool_name": READ, "arguments": {}}
    assert service.call_read("owner", **request) == {"content": [home.sensor]}
    paused = service.change("owner", "pause", server_id=linked["id"], revision=linked["revision"])
    with pytest.raises(McpError, match="mcp_bearer_required"):
        service.prepare("owner", endpoint=ENDPOINT, server_id=linked["id"])
    home.access_token = "fixture-replacement-token"
    replacement = service.prepare("owner", endpoint=ENDPOINT, server_id=linked["id"], bearer_token=home.access_token)
    assert replacement["enabled_tools"] == [READ]
    assert service.list("owner") == {"servers": [paused]}
    service.cancel("owner", draft_id=replacement["id"])
    assert service.list("owner") == {"servers": [paused]}
    replacement = service.prepare("owner", endpoint=ENDPOINT, server_id=linked["id"], bearer_token=home.access_token)
    saved = service.commit("owner", draft_id=replacement["id"], tool_names=[READ])
    assert saved["status"] == "paused" and saved["revision"] > paused["revision"]
    with pytest.raises(CredentialError):
        vault.get(old["credential_ref"], linked["id"], old["credential_generation"])
    assert not service.available_reads("owner")

    resumed = service.change("owner", "resume", server_id=linked["id"], revision=saved["revision"])
    request["revision"] = resumed["revision"]
    assert service.call_read("owner", **request) == {"content": [home.sensor]}
    home.token_revoked = True
    with pytest.raises(McpError, match="mcp_signin_required"):
        service.call_read("owner", **request)
    row, = service.list("owner")["servers"]
    assert row["status"] == "reconnect_required" and row["revision"] > resumed["revision"]
    with connect_database(mcp.path) as connection:
        stored = connection.execute("SELECT * FROM v2_mcp_servers").fetchone()
    service.change("owner", "remove", server_id=row["id"], revision=row["revision"])
    with pytest.raises(CredentialError):
        vault.get(stored["credential_ref"], linked["id"], stored["credential_generation"])
    assert home.calls == [(READ, {}), (READ, {})] and home.intents == []


def test_bearer_rejection_has_no_oauth_fallback_and_echo_is_withheld(mcp):
    home, service = mcp.home, mcp.service
    with pytest.raises(McpError, match="^mcp_bearer_rejected$"):
        service.prepare("owner", endpoint=ENDPOINT, bearer_token="fixture-wrong-token")
    assert service.list("owner") == {"servers": []} and not home.intents
    draft = service.prepare("owner", endpoint=ENDPOINT, bearer_token=home.access_token)
    linked = service.commit("owner", draft_id=draft["id"], tool_names=[READ])
    home.sensor = "The server echoed the header: Bearer " + home.access_token
    with pytest.raises(McpError, match="^mcp_credential_echo$"):
        service.call_read("owner", server_id=linked["id"], revision=linked["revision"], tool_name=READ, arguments={})


def test_bearer_rejects_unsafe_value_and_member_before_network(mcp, monkeypatch):
    def reject_network(*args, **kwargs):
        pytest.fail("Invalid or unauthorized token was sent to the network")

    monkeypatch.setattr(mcp.home, "request", reject_network)
    for token in ("", "Bearer fixture-token", "fixture-token\r\nX-Extra: hello", ["fixture-token"]):
        with pytest.raises(McpError, match="^mcp_bearer_invalid$"):
            mcp.service.prepare("owner", endpoint=ENDPOINT, bearer_token=token)
    with pytest.raises(PermissionError, match="^mcp_admin_required$"):
        mcp.service.prepare("member", endpoint=ENDPOINT, bearer_token="fixture-manual-token")


def test_desktop_ipc_uses_kernel_peer_and_ignores_claimed_actor(mcp, monkeypatch):
    runtime = SimpleNamespace(user="member", user_store=mcp.users,
                              integration_store=mcp.store, mcp_management=mcp.service)
    ipc = V2DaemonServer(SimpleNamespace(runtime=runtime, experimental_owner_only=False), mcp.path)
    ipc._accepting_handlers = True
    peers = []
    monkeypatch.setattr(ipc, "_local_peer_uid", lambda connection: peers.append(connection))
    transport = object()
    request = {"version": PROTOCOL_VERSION, "params": {"action": "list", "values": {}}}
    with pytest.raises(PermissionError, match="mcp_admin_required"):
        ipc._mcp_management(transport, request)
    runtime.user = "owner"
    assert ipc._mcp_management(transport, request) == {"servers": []}
    spoofed = deepcopy(request)
    spoofed["params"]["values"] = {"actor": "owner"}
    with pytest.raises(ValueError, match="mcp_management_payload_invalid"):
        ipc._mcp_management(transport, spoofed)
    mcp.home.auth_required = False
    connected = _connect(mcp)
    request = {
        "version": PROTOCOL_VERSION,
        "params": {"action": "telegram_tools", "values": {
            "server_id": connected["id"], "revision": connected["revision"], "tool_names": [READ],
        }},
    }
    assert ipc._mcp_management(transport, request)["telegram_tool_names"] == [READ]
    with pytest.raises(McpError, match="mcp_revision_mismatch"):
        ipc._mcp_management(transport, request)
    assert peers == [transport] * 5


@pytest.mark.parametrize("endpoint", (
    "http://public.example/mcp", "http://169.254.169.254/", "https://169.254.169.254/",
    "http://0.0.0.0/", "http://127.0.0.1:0/", "https://user:secret@example.test/mcp",
    "https://test.example/mcp?token=secret", "https://test.example/mcp#fragment", "http://2130706433/",
))
def test_endpoint_denies_special_networks_and_inline_secrets(endpoint):
    with pytest.raises(McpError, match="mcp_endpoint_invalid"):
        canonical_url(endpoint)


@pytest.mark.parametrize("cancel", (False, True))
def test_legacy_streamable_http_lifecycle_and_session_close(cancel):
    class Legacy:
        def __init__(self):
            self.calls = []

        def request(self, method, url, *, headers, deadline, body=None, guard=None, rpc_id=None):
            rpc = json.loads(body) if body else {}
            operation = rpc.get("method", "close")
            self.calls.append(operation)
            if operation == "server/discover":
                return HttpResult(400, {}, None)
            if operation == "initialize":
                return HttpResult(200, {"mcp-session-id": "disposable-session"},
                                  {"jsonrpc": "2.0", "id": rpc["id"], "result": {"protocolVersion": "2025-06-18"}})
            assert headers["Mcp-Session-Id"] == "disposable-session"
            assert headers["MCP-Protocol-Version"] == "2025-06-18"
            if operation == "tools/list":
                return HttpResult(200, {}, {"jsonrpc": "2.0", "id": rpc["id"], "result": {"tools": []}})
            return HttpResult(202, {}, None)

    fixture = Legacy()
    revoked = False

    def guard():
        if revoked:
            raise PermissionError("revoked")

    with McpClient(ENDPOINT, http=fixture, guard=guard) as client:
        assert not client.discover()
        revoked = cancel
    assert fixture.calls == ["server/discover", "initialize", "notifications/initialized", "tools/list"] + ([] if cancel else ["close"])


@pytest.mark.parametrize(("auth", "legacy"), [
    pytest.param("oauth", False, id="oauth"),
    pytest.param("bearer", False, id="bearer"),
    pytest.param("bearer", True, id="legacy-bearer"),
])
def test_home_assistant_style_real_http_and_admin_ipc(mcp, auth, legacy):
    """Actual HTTP and Unix-socket paths, synthetic server/provider data."""
    home = mcp.home
    home.omit_discovery = True
    home.legacy = legacy

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def dispatch(self):
            size = int(self.headers.get("Content-Length", 0))
            result = home.request(self.command, home.origin + self.path, headers=self.headers,
                                  body=self.rfile.read(size), deadline=0)
            payload = json.dumps(result.data).encode() if result.data is not None else b""
            self.send_response(result.status)
            for key, value in result.headers.items():
                self.send_header(key, value)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        do_GET = dispatch
        do_POST = dispatch

    try:
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    except OSError as exc:
        if exc.errno in (EACCES, EPERM):
            pytest.skip("Sandbox denies binding disposable loopback listener")
        raise
    thread = threading.Thread(target=lambda: server.serve_forever(poll_interval=.05), daemon=True)
    thread.start()
    home.origin = home.metadata_resource = f"http://127.0.0.1:{server.server_port}"
    endpoint = home.origin + "/api/mcp"
    service = McpManagement(mcp.store, mcp.users, browser=home.open_browser)
    runtime = SimpleNamespace(user="owner", user_store=mcp.users, integration_store=mcp.store, mcp_management=service)
    socket_dir = TemporaryDirectory(prefix="alphonse-mcp-", dir="/tmp")
    socket_path = Path(socket_dir.name) / "daemon.sock"
    ipc = V2DaemonServer(SimpleNamespace(runtime=runtime, experimental_owner_only=True), socket_path)
    try:
        ipc.start()
        client = V2DaemonClient(socket_path, timeout_sec=15)

        def admin(action, **values):
            return client.request("mcp_management", action=action, values=values)

        if auth == "bearer":
            home.access_token = "fixture-manual-token"
            with pytest.raises(RuntimeError, match="^McpError: mcp_endpoint_not_found$"):
                admin("prepare", endpoint=endpoint + "/assist", bearer_token=home.access_token)
            assert admin("list") == {"servers": []}
            draft = admin("prepare", endpoint=endpoint, bearer_token=home.access_token)
            assert draft["stage"] == "review" and home.access_token not in json.dumps(draft)
            assert not home.intents and not home.authorization
        else:
            draft = admin("prepare", endpoint=endpoint)
            assert draft["stage"] == "signin"
            admin("open_signin", draft_id=draft["id"])
            callback = home.authorization["redirect_uri"][0] + "?" + urlencode({
                "state": home.authorization["state"][0], "code": "disposable-auth-code",
            })
            with build_opener(ProxyHandler({})).open(callback, timeout=15) as response:
                assert response.status == 200
        review = admin("status", draft_id=draft["id"])
        assert review["stage"] == "review" and review["auth"] == auth
        if legacy:
            assert review["name"] == "home-assistant"
        linked = admin("commit", draft_id=draft["id"], tool_names=[READ])
        assert linked["auth"] == auth and home.access_token not in json.dumps(linked)
        value = service.call_read("owner", server_id=linked["id"], revision=linked["revision"],
                                  tool_name=READ, arguments={})
        assert value == {"content": [home.sensor]}
        assert home.calls == [(READ, {})]
        admin("remove", server_id=linked["id"], revision=linked["revision"])
        assert admin("list") == {"servers": []}
    finally:
        ipc.stop()
        ipc.wait_quiescent(5)
        socket_dir.cleanup()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
