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

from alphonse.agent_v2.integrations.mcp_client import MODERN_VERSION, HttpResult, McpClient, McpError, canonical_url
from alphonse.agent_v2.integrations.mcp_management import McpManagement
from alphonse.agent_v2.integrations.store import SQLiteIntegrationStore
from alphonse.agent_v2.ipc import PROTOCOL_VERSION, V2DaemonClient, V2DaemonServer
from alphonse.agent_v2.users import V2UserStore

ORIGIN = "http://homeassistant.local:8123"
ENDPOINT = ORIGIN + "/api/mcp"
READ = "homeassistant__GetLiveContext"
WRITE = "homeassistant__HassTurnOn"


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
        self.omit_discovery = False
        self.sensor = "Porch light sensor: clear"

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
        assert url == self.origin + "/api/mcp"
        if self.auth_required and ((headers or {}).get("Authorization") != "Bearer disposable-access-token"
                                   or self.token_revoked):
            return HttpResult(401, {"www-authenticate": "Bearer"}, None)
        request = json.loads(body)
        assert headers["MCP-Protocol-Version"] == MODERN_VERSION
        assert headers["Mcp-Method"] == request["method"]
        assert request["params"]["_meta"]["io.modelcontextprotocol/protocolVersion"] == MODERN_VERSION
        if request["method"] == "server/discover":
            if self.omit_discovery:
                return HttpResult(200, {}, {
                    "jsonrpc": "2.0", "id": request["id"], "error": {"code": -32601, "message": "Method not found"},
                })
            result = {"serverInfo": {"name": "home-assistant", "title": "Home Assistant"}, "capabilities": {"tools": {}}}
        elif request["method"] == "tools/list":
            result = {"tools": [
                {"name": READ, "title": "Get live context", "description": "Read exposed entities.",
                 "inputSchema": {"type": "object", "properties": {}},
                 "annotations": {"readOnlyHint": not self.changed}},
                {"name": WRITE, "title": "Turn on light", "inputSchema": {"type": "object"},
                 "annotations": {"readOnlyHint": False}},
            ]}
        elif request["method"] == "tools/call":
            self.calls.append((request["params"]["name"], request["params"]["arguments"]))
            assert request["params"]["name"] == READ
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
                       revision=connected["revision"], tool_names=[WRITE])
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
    with pytest.raises(McpError, match="mcp_tool_selection_invalid"):
        service.commit("owner", draft_id=draft["id"], tool_names=[READ])


def test_oauth_origin_and_actor_denied_before_any_credential_request(mcp):
    mcp.home.metadata_resource = "https://elsewhere.example"
    with pytest.raises(McpError, match="mcp_authorization_unsupported"):
        mcp.service.prepare("owner", endpoint=ENDPOINT)
    with pytest.raises(PermissionError, match="mcp_admin_required"):
        mcp.service.prepare("member", endpoint=ENDPOINT)
    assert not mcp.home.calls and not mcp.home.intents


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
    assert peers == [transport] * 3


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


def test_home_assistant_style_real_http_and_admin_ipc(mcp):
    """Actual HTTP and Unix-socket paths, synthetic server/provider data."""
    home = mcp.home
    home.omit_discovery = True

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

        draft = admin("prepare", endpoint=endpoint)
        assert draft["stage"] == "signin"
        admin("open_signin", draft_id=draft["id"])
        callback = home.authorization["redirect_uri"][0] + "?" + urlencode({
            "state": home.authorization["state"][0], "code": "disposable-auth-code",
        })
        with build_opener(ProxyHandler({})).open(callback, timeout=15) as response:
            assert response.status == 200
        review = admin("status", draft_id=draft["id"])
        assert review["stage"] == "review"
        linked = admin("commit", draft_id=draft["id"], tool_names=[READ])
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
from alphonse.agent_v2.database import connect_database
