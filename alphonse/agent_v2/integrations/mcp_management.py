"""Admin-owned MCP connections and revision-bound tool grants."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from hashlib import sha256
import json
import os
import re
import sqlite3
import threading
from time import monotonic, time
from urllib.parse import urlsplit
from uuid import uuid4

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError

from alphonse.agent_v2.database import configure_connection, connect_database

from .credentials import CredentialError
from .home_assistant_context import ASSIST_SNAPSHOT_URI, is_live_context
from .mcp_client import McpClient, McpError, McpHttp, canonical_url
from .mcp_oauth import McpBrowserCallback, OAuthAttempt, OAuthEndpoints, discover_oauth, open_browser, refresh


_DRAFT_LIFETIME = 300
_MAX_DRAFTS = 8
_MAX_SERVERS = 32
_BEARER_TOKEN = re.compile(r"[A-Za-z0-9._~+/\-]+=*\Z")


def _valid_bearer_token(value):
    return isinstance(value, str) and 0 < len(value) <= 8192 and _BEARER_TOKEN.fullmatch(value) is not None


@dataclass
class _Draft:
    id: str
    actor: str
    endpoint: str
    name: str
    server_id: str
    revision: int | None
    auth: str
    stage: str
    expires_at: float
    tools: list[dict] = field(default_factory=list)
    enabled_tools: list[str] = field(default_factory=list)
    error: str = ""
    endpoints: OAuthEndpoints | None = None
    attempt: OAuthAttempt | None = field(default=None, repr=False)
    credentials: dict[str, str] = field(default_factory=dict, repr=False)
    exchanging: bool = False
    catalog_only: bool = False


class McpManagement:
    def __init__(self, integration_store, users, *, http=None, browser=None, callback_factory=McpBrowserCallback):
        self._db = integration_store.db_path
        self._vault = integration_store.credential_vault
        self._users = users
        self._http = http or McpHttp()
        self._browser = browser or open_browser
        self._callback = callback_factory(self._complete)
        self._drafts: dict[str, _Draft] = {}
        self._lock = threading.RLock()
        self._refresh_lock = threading.Lock()
        self._stopped = False
        self._initialized = False
        self._memory = None

    @contextmanager
    def _connection(self):
        if self._db == ":memory:" and self._memory is None:
            self._memory = configure_connection(sqlite3.connect(":memory:", check_same_thread=False), persistent=False)
        connection = self._memory if self._memory is not None else connect_database(self._db)
        try:
            with connection:
                if not self._initialized:
                    connection.executescript("""
                        CREATE TABLE IF NOT EXISTS v2_mcp_servers (
                            server_id TEXT PRIMARY KEY, owner TEXT NOT NULL, endpoint TEXT NOT NULL,
                            name TEXT NOT NULL, auth TEXT NOT NULL, status TEXT NOT NULL,
                            revision INTEGER NOT NULL, tools_json TEXT NOT NULL, enabled_json TEXT NOT NULL,
                            credential_ref TEXT NOT NULL, credential_generation INTEGER NOT NULL,
                            UNIQUE(owner, endpoint)
                        ) STRICT;
                        CREATE TABLE IF NOT EXISTS v2_mcp_credential_cleanup (
                            reference TEXT PRIMARY KEY
                        ) STRICT;
                    """)
                    self._initialized = True
                yield connection
        finally:
            if connection is not self._memory:
                connection.close()

    def _admin(self, actor):
        if self._stopped:
            raise McpError("mcp_server_unavailable")
        user = self._users.get_user(actor)
        if (user is None or user.is_active is not True or user.role not in ("owner", "admin")
                or not self._users.is_admin(actor)):
            raise PermissionError("mcp_admin_required")

    def _same_authority_database(self, connection):
        main = next((row[2] for row in connection.execute("PRAGMA database_list") if row[1] == "main"), "")
        try:
            return bool(main and os.path.samefile(main, self._db) and os.path.samefile(main, self._users.db_path))
        except OSError:
            return False

    @staticmethod
    def _active_admin(connection, actor):
        return connection.execute("""
            SELECT 1 FROM v2_user_settings s JOIN v2_users u ON u.user_id=s.value
            WHERE s.key='admin_user_id' AND s.value=? AND u.role IN ('admin','owner') AND u.is_active=1
        """, (actor,)).fetchone() is not None

    @contextmanager
    def _write(self, connection, actor):
        with connection:
            connection.execute("BEGIN IMMEDIATE")
            if self._same_authority_database(connection):
                if self._stopped or not self._active_admin(connection, actor):
                    raise PermissionError("mcp_admin_required")
            else:
                # Isolated synthetic/runtime stores do not share the user DB.
                self._admin(actor)
            yield

    @staticmethod
    def _public_tool(tool):
        return dict({key: tool[key] for key in ("name", "title", "description", "read_only")},
                    selectable=bool(tool["input_schema"]))

    @classmethod
    def _public_server(cls, row):
        return dict(id=row["server_id"], name=row["name"], endpoint=row["endpoint"], auth=row["auth"],
                    status=row["status"], revision=row["revision"],
                    tools=[cls._public_tool(tool) for tool in json.loads(row["tools_json"])],
                    enabled_tools=json.loads(row["enabled_json"]))

    @classmethod
    def _public_draft(cls, draft):
        return dict(id=draft.id, name=draft.name or urlsplit(draft.endpoint).hostname,
                    endpoint=draft.endpoint, auth=draft.auth, stage=draft.stage,
                    tools=[cls._public_tool(tool) for tool in draft.tools],
                    enabled_tools=list(draft.enabled_tools),
                    **({"error": draft.error} if draft.error else {}))

    @staticmethod
    def _server(connection, actor, server_id, revision=None):
        if not isinstance(server_id, str) or not server_id or len(server_id) != 32:
            raise McpError("mcp_server_unavailable")
        row = connection.execute("SELECT * FROM v2_mcp_servers WHERE owner=? AND server_id=?",
                                 (actor, server_id)).fetchone()
        if row is None:
            raise McpError("mcp_server_unavailable")
        if revision is not None and (type(revision) is not int or row["revision"] != revision):
            raise McpError("mcp_revision_mismatch")
        return row

    def _prune(self):
        now = monotonic()
        for draft_id in list(self._drafts):
            if self._drafts[draft_id].expires_at <= now:
                del self._drafts[draft_id]

    def _draft(self, actor, draft_id):
        self._prune()
        draft = self._drafts.get(draft_id) if isinstance(draft_id, str) else None
        if draft is None or draft.actor != actor:
            raise McpError("mcp_draft_expired")
        return draft

    def _guard(self, actor, guard):
        def check():
            self._admin(actor)
            if guard is not None:
                guard()

        return check

    def _discover(self, endpoint, *, token=None, deadline, guard, include_assist_snapshot=True):
        with McpClient(endpoint, http=self._http, token=token, deadline=deadline, guard=guard) as client:
            tools = client.discover(include_assist_snapshot=include_assist_snapshot)
            return client.server_name, tools

    def list(self, actor):
        self._admin(actor)
        with self._lock, self._connection() as connection:
            self._prune()
            return {"servers": [self._public_server(row) for row in connection.execute(
                "SELECT * FROM v2_mcp_servers WHERE owner=? ORDER BY lower(name), server_id", (actor,))]}

    @staticmethod
    def _name(value):
        if not isinstance(value, str) or len(value) > 80 or any(not char.isprintable() for char in value):
            raise McpError("mcp_endpoint_invalid")
        return value.strip()

    def _target(self, connection, actor, endpoint, server_id):
        if server_id is not None:
            row = self._server(connection, actor, server_id)
            if endpoint != row["endpoint"]:
                raise McpError("mcp_revision_mismatch")
            return row
        if connection.execute("SELECT 1 FROM v2_mcp_servers WHERE owner=? AND endpoint=?",
                              (actor, endpoint)).fetchone() is not None:
            raise McpError("mcp_endpoint_already_added")
        if connection.execute("SELECT count(*) FROM v2_mcp_servers WHERE owner=?", (actor,)).fetchone()[0] >= _MAX_SERVERS:
            raise McpError("mcp_server_limit")
        return None

    @staticmethod
    def _retained_selection(row, tools):
        allowed = set(json.loads(row["enabled_json"]))
        previous = {tool["name"]: tool for tool in json.loads(row["tools_json"]) if tool["name"] in allowed}
        return [tool["name"] for tool in tools if tool["input_schema"] and previous.get(tool["name"]) == tool]

    def prepare(self, actor, *, endpoint, display_name="", server_id=None, bearer_token=None, guard=None):
        check = self._guard(actor, guard)
        check()
        endpoint = canonical_url(endpoint)
        display_name = self._name(display_name)
        if bearer_token is not None and not _valid_bearer_token(bearer_token):
            raise McpError("mcp_bearer_invalid")
        with self._lock, self._connection() as connection:
            target = self._target(connection, actor, endpoint, server_id)
        if bearer_token is None and target is not None and target["auth"] == "bearer":
            raise McpError("mcp_bearer_required")
        draft = _Draft(uuid4().hex, actor, endpoint, display_name or (target["name"] if target else ""),
                       target["server_id"] if target else uuid4().hex, target["revision"] if target else None,
                       "bearer" if bearer_token is not None else "public", "review", monotonic() + _DRAFT_LIFETIME)
        deadline = monotonic() + 10
        try:
            discovered_name, draft.tools = self._discover(endpoint, token=bearer_token, deadline=deadline, guard=check)
            draft.name = draft.name or discovered_name or urlsplit(draft.endpoint).hostname
            if bearer_token is not None:
                draft.credentials = {"access_token": bearer_token}
        except McpError as exc:
            if bearer_token is not None and exc.status in (401, 403):
                raise McpError("mcp_bearer_rejected") from None
            if exc.status != 401:
                raise
            draft.auth, draft.stage = "oauth", "signin"
            draft.endpoints = discover_oauth(self._http, endpoint, exc.resource_metadata,
                                            deadline=deadline, guard=check)
        with self._lock, self._connection() as connection:
            check()
            current = self._target(connection, actor, endpoint, server_id)
            if current is not None:
                if current["revision"] != draft.revision:
                    raise McpError("mcp_revision_mismatch")
                draft.enabled_tools = self._retained_selection(current, draft.tools)
            return self._store_draft(draft)

    def _store_draft(self, draft):
        self._prune()
        if len(self._drafts) >= _MAX_DRAFTS:
            raise McpError("mcp_draft_limit")
        self._drafts[draft.id] = draft
        return self._public_draft(draft)

    def refresh_tools(self, actor, *, server_id, revision, guard=None):
        """Stage newly discovered tools for review. Keep the existing grant until commit."""
        check = self._guard(actor, guard)
        tools = self._discover_saved(actor, server_id, revision, check, include_assist_snapshot=True)
        with self._lock, self._connection() as connection:
            check()
            row = self._probe_server(connection, actor, server_id, revision)
            draft = _Draft(uuid4().hex, actor, row["endpoint"], row["name"], server_id, revision,
                           row["auth"], "review", monotonic() + _DRAFT_LIFETIME,
                           tools=tools, enabled_tools=self._retained_selection(row, tools), catalog_only=True)
            return self._store_draft(draft)

    def status(self, actor, *, draft_id):
        self._admin(actor)
        with self._lock:
            return self._public_draft(self._draft(actor, draft_id))

    def open_signin(self, actor, *, draft_id, guard=None):
        check = self._guard(actor, guard)
        with self._lock, self._connection() as connection:
            check()
            draft = self._draft(actor, draft_id)
            if draft.stage not in ("signin", "failed") or draft.endpoints is None or draft.exchanging:
                raise McpError("mcp_draft_pending")
            if draft.revision is not None:
                self._server(connection, actor, draft.server_id, draft.revision)
            redirect = self._callback.listen()
            attempt = OAuthAttempt.build(draft.endpoints, redirect)
            try:
                if not self._browser(attempt.authorization_url):
                    raise OSError()
            except (OSError, ValueError):
                raise McpError("mcp_browser_unavailable") from None
            draft.attempt = attempt
            draft.stage, draft.error = "signin", ""
            return self._public_draft(draft)

    def _complete(self, state, code) -> bool:
        with self._lock:
            self._prune()
            draft = next((item for item in self._drafts.values()
                          if item.attempt is not None and item.attempt.state == state), None)
            if draft is None or draft.stage != "signin" or draft.exchanging:
                return False
            self._admin(draft.actor)
            attempt = draft.attempt
            draft.attempt = None
            if code is None:
                draft.stage = "failed"
                draft.error = "mcp_signin_cancelled"
                return False
            draft.exchanging = True

        def check():
            with self._lock:
                self._admin(draft.actor)
                if self._draft(draft.actor, draft.id) is not draft:
                    raise McpError("mcp_draft_expired")

        try:
            deadline = monotonic() + 12
            credentials = attempt.exchange(self._http, code, deadline=deadline, guard=check)
            discovered_name, tools = self._discover(draft.endpoint, token=credentials["access_token"],
                                                    deadline=deadline, guard=check)
            with self._lock, self._connection() as connection:
                check()
                if draft.revision is not None:
                    current = self._server(connection, draft.actor, draft.server_id, draft.revision)
                    draft.enabled_tools = self._retained_selection(current, tools)
                draft.tools = tools
                draft.name = draft.name or discovered_name or urlsplit(draft.endpoint).hostname
                draft.credentials = {**credentials, "token_endpoint": attempt.endpoints.token,
                                     "resource": attempt.endpoints.resource, "client_id": attempt.client_id}
                draft.stage, draft.error, draft.exchanging = "review", "", False
                return True
        except Exception as exc:
            with self._lock:
                if self._drafts.get(draft.id) is draft:
                    draft.stage, draft.exchanging = "failed", False
                    draft.error = str(exc) if isinstance(exc, McpError) else "mcp_signin_failed"
            return False

    def cancel(self, actor, *, draft_id):
        self._admin(actor)
        with self._lock:
            self._draft(actor, draft_id)
            del self._drafts[draft_id]
        return {"cancelled": True}

    @staticmethod
    def _selection(tools, requested, *, allow_empty=False):
        if (not isinstance(requested, list) or len(requested) > 96
                or any(not isinstance(item, str) for item in requested)
                or len(set(requested)) != len(requested) or not requested and not allow_empty):
            raise McpError("mcp_tool_selection_invalid")
        available = {row["name"] for row in tools if row["input_schema"]}
        if not set(requested) <= available:
            raise McpError("mcp_tool_selection_invalid")
        return requested

    def _save_credentials(self, server_id, generation, credentials):
        try:
            return self._vault.put(server_id, generation, credentials)
        except CredentialError:
            raise McpError("mcp_credential_unavailable") from None

    @staticmethod
    def _retire_credential(connection, reference):
        if reference:
            connection.execute("INSERT OR IGNORE INTO v2_mcp_credential_cleanup VALUES (?)", (reference,))

    def _reap(self, connection):
        # The first transaction has already ended. Cleanup failure keeps a
        # durable tombstone while the old credential stays unreachable by MCP.
        for row in connection.execute("SELECT reference FROM v2_mcp_credential_cleanup LIMIT 8").fetchall():
            try:
                self._vault.delete(row["reference"])
            except CredentialError:
                continue
            connection.execute("DELETE FROM v2_mcp_credential_cleanup WHERE reference=?", (row["reference"],))

    def commit(self, actor, *, draft_id, tool_names, guard=None):
        check = self._guard(actor, guard)
        with self._lock, self._connection() as connection:
            check()
            draft = self._draft(actor, draft_id)
            if draft.stage != "review":
                raise McpError("mcp_draft_pending")
            selected = self._selection(draft.tools, tool_names, allow_empty=draft.catalog_only)
            row = self._target(connection, actor, draft.endpoint, draft.server_id if draft.revision is not None else None)
            if row is not None and draft.revision != row["revision"]:
                raise McpError("mcp_revision_mismatch")
            if draft.catalog_only:
                # OAuth refresh may have rotated the token since discovery. Never
                # copy credentials into the draft or overwrite them on approval.
                with self._write(connection, actor):
                    check()
                    cursor = connection.execute("""
                        UPDATE v2_mcp_servers SET tools_json=?, enabled_json=?, revision=revision+1
                        WHERE owner=? AND server_id=? AND revision=? AND status='connected'
                    """, (json.dumps(draft.tools), json.dumps(selected), actor, draft.server_id, draft.revision))
                    if cursor.rowcount != 1:
                        raise McpError("mcp_revision_mismatch")
                del self._drafts[draft.id]
                return self._public_server(self._server(connection, actor, draft.server_id))
            credential_generation = (row["credential_generation"] if row is not None else 0) + 1
            reference = ""
            try:
                if draft.auth == "oauth" and int(draft.credentials.get("expires_at", "0")) <= time():
                    raise McpError("mcp_signin_failed")
                if draft.auth in ("oauth", "bearer"):
                    reference = self._save_credentials(draft.server_id, credential_generation, draft.credentials)
                check()
                with self._write(connection, actor):
                    if row is None:
                        connection.execute("""
                            INSERT INTO v2_mcp_servers (server_id, owner, endpoint, name, auth, status, revision,
                                                        tools_json, enabled_json, credential_ref, credential_generation)
                            VALUES (?, ?, ?, ?, ?, 'connected', 1, ?, ?, ?, ?)
                        """, (draft.server_id, actor, draft.endpoint, draft.name, draft.auth,
                              json.dumps(draft.tools), json.dumps(selected), reference, credential_generation))
                    else:
                        status = "paused" if draft.auth == "bearer" and row["status"] == "paused" else "connected"
                        cursor = connection.execute("""
                            UPDATE v2_mcp_servers SET name=?, auth=?, status=?, revision=revision+1,
                            tools_json=?, enabled_json=?, credential_ref=?, credential_generation=?
                            WHERE owner=? AND server_id=? AND revision=?
                        """, (draft.name, draft.auth, status, json.dumps(draft.tools), json.dumps(selected), reference,
                              credential_generation, actor, draft.server_id, draft.revision))
                        if cursor.rowcount != 1:
                            raise McpError("mcp_revision_mismatch")
                        self._retire_credential(connection, row["credential_ref"])
            except Exception:
                if reference:
                    self._retire_credential(connection, reference)
                    self._reap(connection)
                raise
            del self._drafts[draft.id]
            self._reap(connection)
            return self._public_server(self._server(connection, actor, draft.server_id))

    def change(self, actor, action, *, server_id, revision, tool_names=None, guard=None):
        check = self._guard(actor, guard)
        with self._lock, self._connection() as connection:
            check()
            row = self._server(connection, actor, server_id, revision)
            if type(revision) is not int:
                raise McpError("mcp_revision_mismatch")
            current = row["status"]
            status, enabled = current, row["enabled_json"]
            if action == "pause" and current == "connected":
                status = "paused"
            elif action == "resume" and current == "paused":
                status = "connected"
            elif action == "update_tools" and current in ("connected", "paused"):
                selected = self._selection(json.loads(row["tools_json"]), tool_names, allow_empty=True)
                enabled = json.dumps(selected)
            elif action != "remove":
                raise McpError("mcp_revision_mismatch")
            check()
            with self._write(connection, actor):
                if action == "remove":
                    cursor = connection.execute("DELETE FROM v2_mcp_servers WHERE owner=? AND server_id=? AND revision=?",
                                                (actor, server_id, revision))
                    self._retire_credential(connection, row["credential_ref"])
                else:
                    cursor = connection.execute("""
                        UPDATE v2_mcp_servers SET status=?, enabled_json=?, revision=revision+1
                        WHERE owner=? AND server_id=? AND revision=?
                    """, (status, enabled, actor, server_id, revision))
                if cursor.rowcount != 1:
                    raise McpError("mcp_revision_mismatch")
            if action == "remove":
                self._reap(connection)
                pending = connection.execute("SELECT 1 FROM v2_mcp_credential_cleanup WHERE reference=?",
                                             (row["credential_ref"],)).fetchone() is not None
                return {"removed": True, "credential_cleanup_pending": pending}
            return self._public_server(self._server(connection, actor, server_id))

    def available_reads(self, actor):
        return self._available_tools(actor, read_only=True)

    def available_writes(self, actor):
        return self._available_tools(actor, read_only=False)

    def connection_targets(self, actor):
        """Project saved connection targets and bounded read availability from Settings."""
        with self._lock:
            self._admin(actor)
            with self._connection() as connection:
                targets = []
                for row in connection.execute("""SELECT server_id, revision, name, tools_json, enabled_json
                    FROM v2_mcp_servers WHERE owner=? AND status='connected' ORDER BY lower(name), server_id""", (actor,)):
                    selectable = [tool for tool in json.loads(row['tools_json']) if tool['input_schema']]
                    approved = set(json.loads(row['enabled_json']))
                    reads = {tool['name'] for tool in selectable if tool['read_only'] is True}
                    targets.append({'server_id': row['server_id'], 'revision': row['revision'], 'name': row['name'],
                                    'offered_read': bool(reads), 'approved_read': bool(reads & approved),
                                    'approved_write': any(tool['read_only'] is False and tool['name'] in approved
                                                          for tool in selectable)})
                return targets

    def _probe_server(self, connection, actor, server_id, revision):
        if type(revision) is not int:
            raise McpError("mcp_revision_mismatch")
        row = self._server(connection, actor, server_id, revision)
        if row["status"] != "connected":
            raise PermissionError("mcp_connection_probe_not_allowed")
        return row

    def valid_connection_probe(self, actor, server_id, revision, *, connection=None):
        """Verify the saved connection scope, including inside an owner claim transaction."""
        try:
            if connection is not None:
                if (self._stopped or not connection.in_transaction or not self._same_authority_database(connection)
                        or not self._active_admin(connection, actor)):
                    return False
                self._probe_server(connection, actor, server_id, revision)
            else:
                with self._lock:
                    self._admin(actor)
                    with self._connection() as current:
                        self._probe_server(current, actor, server_id, revision)
        except (OSError, TypeError, ValueError, sqlite3.Error):
            return False
        return True

    def _available_tools(self, actor, *, read_only):
        self._admin(actor)
        with self._lock, self._connection() as connection:
            return self._approved_tools(connection, actor, read_only=read_only)

    def approved_tools_locked(self, connection, actor):
        if (self._stopped or not connection.in_transaction
                or not self._same_authority_database(connection) or not self._active_admin(connection, actor)):
            raise PermissionError("mcp_admin_required")
        return self._approved_tools(connection, actor)

    def _approved_tools(self, connection, actor, *, read_only=None):
        result = []
        for row in connection.execute("""
            SELECT server_id, name, revision, enabled_json, tools_json FROM v2_mcp_servers
            WHERE owner=? AND status='connected' ORDER BY lower(name), server_id
        """, (actor,)):
            allowed = set(json.loads(row["enabled_json"]))
            result.extend(dict(tool, server_id=row["server_id"], revision=row["revision"], server_name=row["name"])
                          for tool in json.loads(row["tools_json"])
                          if (read_only is None or tool["read_only"] is read_only)
                          and tool["input_schema"] and tool["name"] in allowed)
        return result

    def _tool_grant(self, actor, server_id, revision, tool_name, *, read_only):
        self._admin(actor)
        if type(revision) is not int:
            raise McpError("mcp_revision_mismatch")
        with self._lock, self._connection() as connection:
            row = self._server(connection, actor, server_id, revision)
        return row, self._enabled_tool(row, tool_name, read_only=read_only)

    @staticmethod
    def _enabled_tool(row, tool_name, *, read_only, status="connected"):
        if row["status"] != status or tool_name not in json.loads(row["enabled_json"]):
            raise PermissionError("mcp_tool_not_allowed")
        tool = next((entry for entry in json.loads(row["tools_json"])
                     if entry["name"] == tool_name and entry["read_only"] is read_only and entry["input_schema"]), None)
        if tool is None:
            raise PermissionError("mcp_tool_not_allowed")
        return tool

    def valid_read_grant(self, actor, *, server_id, revision, tool_name):
        return self._valid_grant(actor, server_id, revision, tool_name, read_only=True)

    def valid_write_grant(self, actor, *, server_id, revision, tool_name):
        return self._valid_grant(actor, server_id, revision, tool_name, read_only=False)

    def _valid_grant(self, actor, server_id, revision, tool_name, *, read_only):
        try:
            self._tool_grant(actor, server_id, revision, tool_name, read_only=read_only)
        except (McpError, PermissionError):
            return False
        return True

    def valid_read_grant_locked(self, connection, actor, *, server_id, revision, tool_name):
        return self._valid_grant_locked(connection, actor, server_id, revision, tool_name, read_only=True)

    def valid_write_grant_locked(self, connection, actor, *, server_id, revision, tool_name):
        return self._valid_grant_locked(connection, actor, server_id, revision, tool_name, read_only=False)

    def _valid_grant_locked(self, connection, actor, server_id, revision, tool_name, *, read_only):
        """Recheck the grant and owner inside the caller's shared DB transaction."""
        if self._stopped or type(revision) is not int or not connection.in_transaction:
            return False
        try:
            if not self._same_authority_database(connection) or not self._active_admin(connection, actor):
                return False
            self._enabled_tool(self._server(connection, actor, server_id, revision),
                               tool_name, read_only=read_only)
        except (OSError, TypeError, ValueError, sqlite3.Error):
            return False
        return True

    def effect_endpoint_digest_locked(self, connection, actor, *, server_id, revision, tool_name, read_only):
        """Bind a dispatch fence to the endpoint under a live operation grant."""
        if not self._valid_grant_locked(connection, actor, server_id, revision, tool_name, read_only=read_only):
            return None
        endpoint = self._server(connection, actor, server_id, revision)["endpoint"]
        return sha256(endpoint.encode()).hexdigest()

    def valid_reconnect_receipt(self, actor, *, server_id, revision, tool_name, connection=None):
        """An auth/schema failure can be reported to the same admin after it invalidates its grant."""
        if self._stopped or type(revision) is not int:
            return False
        try:
            if connection is None:
                with self._lock, self._connection() as current:
                    return self.valid_reconnect_receipt(actor, server_id=server_id, revision=revision,
                                                        tool_name=tool_name, connection=current)
            if not self._same_authority_database(connection) or not self._active_admin(connection, actor):
                return False
            self._enabled_tool(self._server(connection, actor, server_id, revision + 1),
                               tool_name, read_only=False, status="reconnect_required")
        except (OSError, TypeError, ValueError, sqlite3.Error):
            return False
        return True

    def _mark_reconnect(self, actor, server_id, revision):
        with self._lock, self._connection() as connection, self._write(connection, actor):
            changed = connection.execute("""
                UPDATE v2_mcp_servers SET status='reconnect_required', revision=revision+1
                WHERE owner=? AND server_id=? AND revision=? AND status='connected'
            """, (actor, server_id, revision))
            return changed.rowcount == 1

    def _access_token(self, actor, snapshot, *, deadline, guard):
        if snapshot["auth"] == "public":
            return None
        server_id, revision = snapshot["server_id"], snapshot["revision"]
        # Serialize refreshes, including the write of the rotated refresh token.
        with self._refresh_lock:
            guard()
            with self._lock, self._connection() as connection:
                row = self._server(connection, actor, server_id, revision)
            old_reference, generation = row["credential_ref"], row["credential_generation"]
            try:
                credentials = self._vault.get(old_reference, server_id, generation)
            except CredentialError:
                raise McpError("mcp_credential_storage_unavailable") from None
            if row["auth"] == "bearer":
                token = credentials.get("access_token")
                if not _valid_bearer_token(token):
                    raise McpError("mcp_credential_unavailable")
                return token
            if int(credentials["expires_at"]) > int(time()) + 30:
                return credentials["access_token"]
            credentials = refresh(self._http, row["endpoint"], credentials, deadline=deadline, guard=guard)
            with self._lock, self._connection() as connection:
                guard()
                reference = self._save_credentials(server_id, generation + 1, credentials)
                try:
                    with self._write(connection, actor):
                        cursor = connection.execute("""
                            UPDATE v2_mcp_servers SET credential_ref=?, credential_generation=?
                            WHERE owner=? AND server_id=? AND revision=? AND credential_ref=?
                        """, (reference, generation + 1, actor, server_id, revision, old_reference))
                        if cursor.rowcount != 1:
                            raise McpError("mcp_revision_mismatch")
                        self._retire_credential(connection, old_reference)
                except Exception:
                    self._retire_credential(connection, reference)
                    self._reap(connection)
                    raise
                self._reap(connection)
            return credentials["access_token"]

    def call_read(self, actor, *, server_id, revision, tool_name, arguments, guard=None):
        return self._call_tool(actor, server_id, revision, tool_name, arguments, guard=guard, read_only=True)

    def check_connection(self, actor, *, server_id, revision, guard):
        """Run authenticated discovery on the saved connection and discard its catalog."""
        self._discover_saved(actor, server_id, revision, guard, include_assist_snapshot=False)

    def _discover_saved(self, actor, server_id, revision, guard, *, include_assist_snapshot):
        if not callable(guard):
            raise PermissionError("mcp_connection_probe_requires_owner_dispatch")
        guard()
        with self._lock:
            self._admin(actor)
            with self._connection() as connection:
                snapshot = self._probe_server(connection, actor, server_id, revision)

        def check():
            guard()
            if not self.valid_connection_probe(actor, server_id, revision):
                raise PermissionError("mcp_connection_probe_not_allowed")

        deadline = monotonic() + 12
        phase = "authorization"
        try:
            token = self._access_token(actor, snapshot, deadline=deadline, guard=check)
            phase = "discovery"
            _, tools = self._discover(snapshot["endpoint"], token=token, deadline=deadline, guard=check,
                                      include_assist_snapshot=include_assist_snapshot)
        except McpError as exc:
            check()
            exc.phase = phase
            raise
        check()
        return tools

    def call_write(self, actor, *, server_id, revision, tool_name, arguments, guard, before_dispatch=None):
        if not callable(guard):
            raise PermissionError("mcp_write_requires_owner_dispatch")
        return self._call_tool(actor, server_id, revision, tool_name, arguments, guard=guard, read_only=False,
                               before_dispatch=before_dispatch)

    def read_reconciliation_context(self, actor, *, server_id, revision, tool_name, guard):
        if not callable(guard) or not is_live_context(tool_name):
            raise PermissionError("mcp_tool_not_allowed")
        return self._call_tool(actor, server_id, revision, tool_name, {}, guard=guard, read_only=True, timeout=6)

    def read_control_context(self, actor, *, server_id, revision, guard):
        """Use only a uniquely selected, individually approved snapshot on the same server."""
        guard()
        self._admin(actor)
        with self._lock, self._connection() as connection:
            row = self._server(connection, actor, server_id, revision)
            enabled = set(json.loads(row["enabled_json"]))
            tools = [tool for tool in json.loads(row["tools_json"]) if tool["name"] in enabled
                     and tool["input_schema"] and is_live_context(tool["name"])]
        if len(tools) != 1:
            return None
        tool, = tools
        # Older Home Assistant servers omit the read-only annotation. This
        # exception is scoped to the approved GetLiveContext contract.
        return self._call_tool(actor, server_id, revision, tool["name"], {},
                               guard=guard, read_only=tool["read_only"], timeout=6)

    def _call_tool(self, actor, server_id, revision, tool_name, arguments, *, guard, read_only, timeout=12,
                   before_dispatch=None):
        snapshot, tool = self._tool_grant(actor, server_id, revision, tool_name, read_only=read_only)
        schema = tool["input_schema"]
        if not isinstance(arguments, dict) or ("additionalProperties" not in schema
                and set(arguments) - set(schema.get("properties", {}))):
            raise McpError("mcp_tool_arguments_invalid")
        try:
            Draft202012Validator(schema).validate(arguments)
        except (ValidationError, RecursionError):
            raise McpError("mcp_tool_arguments_invalid") from None

        def check():
            if guard is not None:
                guard()
            self._tool_grant(actor, server_id, revision, tool_name, read_only=read_only)

        deadline = monotonic() + timeout
        phase = "authorization"
        assist_snapshot = tool_name == ASSIST_SNAPSHOT_URI
        try:
            token = self._access_token(actor, snapshot, deadline=deadline, guard=check)
            phase = "discovery"
            with McpClient(snapshot["endpoint"], http=self._http, token=token, deadline=deadline, guard=check) as client:
                catalog = client.discover(include_assist_snapshot=assist_snapshot)
                current = next((entry for entry in catalog if entry["name"] == tool_name), None)
                if current != tool:
                    raise McpError("mcp_tool_result_unavailable" if assist_snapshot else "mcp_tool_changed")
                phase = "invocation"
                if before_dispatch is not None:
                    check()
                    before_dispatch()
                result = (client.read_assist_snapshot() if assist_snapshot
                          else client.call(tool_name, arguments, allow_empty=not read_only))
            check()
            return result
        except McpError as exc:
            exc.phase = phase
            if (exc.status == 401 or (exc.status == 403 and snapshot["auth"] == "bearer")
                    or str(exc) in ("mcp_signin_failed", "mcp_credential_unavailable", "mcp_tool_changed")):
                # A late response cannot invalidate a changed or cancelled grant.
                check()
                exc.reconnect_required = self._mark_reconnect(actor, server_id, revision)
            raise

    def stop(self):
        with self._lock:
            self._stopped = True
            self._drafts.clear()
        self._callback.stop()

    def wait_quiescent(self, timeout=None):
        return self._callback.wait_quiescent(timeout)
