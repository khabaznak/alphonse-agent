"""Bounded MCP Streamable HTTP transport for an explicitly configured endpoint."""
from __future__ import annotations

from dataclasses import dataclass
import http.client
import ipaddress
import json
import re
import socket
import ssl
import threading
from time import monotonic
from urllib.parse import urlsplit, urlunsplit

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError

from .home_assistant_context import (
    ASSIST_SNAPSHOT_MIME, ASSIST_SNAPSHOT_URI, control_error, expected_power_state, is_live_context,
)


MODERN_VERSION = "2026-07-28"
_LEGACY_VERSIONS = {"2025-11-25", "2025-06-18", "2025-03-26"}
_NAME = re.compile(r"[A-Za-z0-9_.-]{1,128}\Z")
_HOST = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\Z")
_SCOPE_ADDRESSES = tuple(map(ipaddress.ip_network, ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "fc00::/7")))
_MAX_BYTES = 384 * 1024
_RESOLVER_SLOTS = threading.BoundedSemaphore(8)


class McpError(ValueError):
    """A stable public code. Never carry request arguments or upstream text."""

    def __init__(self, reason, *, status=0, rpc_code=None, resource_metadata="", versions=(), provider_code=None):
        super().__init__(reason)
        self.status = status
        self.rpc_code = rpc_code
        self.resource_metadata = resource_metadata
        self.versions = versions
        self.provider_code = provider_code
        self.phase = "validation"
        self.reconnect_required = False


def canonical_url(value: str, *, query: bool = False) -> str:
    if (type(value) is not str or not value or len(value) > 2048
            or any(not char.isascii() or ord(char) <= 32 or ord(char) == 127 for char in value)
            or "\\" in value or "#" in value or not query and "?" in value):
        raise McpError("mcp_endpoint_invalid")
    try:
        parts = urlsplit(value)
        host = parts.hostname
        port = parts.port
        if parts.scheme not in ("http", "https") or not host or parts.username is not None or port == 0:
            raise ValueError()
        try:
            address = ipaddress.ip_address(host)
            if not _address_allowed(address, local=_local_address(address)):
                raise ValueError()
            host = address.compressed
            local = _local_address(address)
            if address.version == 6:
                host = f"[{host}]"
        except ValueError:
            if ":" in host or not all(_HOST.fullmatch(label) for label in host.split(".")):
                raise ValueError() from None
            # Ambiguous numeric addresses could be interpreted as alternate IPv4 by DNS.
            if not host.split(".")[-1][0].isalpha():
                raise ValueError() from None
            local = host == "localhost" or host.endswith(".local")
        if parts.scheme == "http" and not local:
            raise ValueError()
        default = 80 if parts.scheme == "http" else 443
        netloc = host if port in (None, default) else f"{host}:{port}"
        return urlunsplit((parts.scheme, netloc, parts.path or "/", parts.query, ""))
    except ValueError:
        raise McpError("mcp_endpoint_invalid") from None


def origin(url: str) -> str:
    parts = urlsplit(url)
    return f"{parts.scheme}://{parts.netloc}"


def _local_address(address) -> bool:
    return address.is_loopback or any(address in net for net in _SCOPE_ADDRESSES)


def _address_allowed(address, *, local: bool) -> bool:
    if getattr(address, "ipv4_mapped", None) is not None:
        return False
    if local:
        return _local_address(address)
    return address.is_global and not (address.is_multicast or address.is_reserved)


def _remaining(deadline: float) -> float:
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise McpError("mcp_endpoint_unreachable")
    return remaining


def _resolve(host, port, deadline):
    if not _RESOLVER_SLOTS.acquire(timeout=min(2, _remaining(deadline))):
        raise McpError("mcp_endpoint_unreachable")
    result = []
    complete = threading.Event()

    def run():
        try:
            result.extend(socket.getaddrinfo(host, port, type=socket.SOCK_STREAM))
        except OSError:
            pass
        finally:
            _RESOLVER_SLOTS.release()
            complete.set()

    try:
        threading.Thread(target=run, daemon=True, name="alphonse-mcp-dns").start()
    except RuntimeError:
        _RESOLVER_SLOTS.release()
        raise McpError("mcp_endpoint_unreachable") from None
    if not complete.wait(min(2, _remaining(deadline))) or not result:
        raise McpError("mcp_endpoint_unreachable")
    return result


def _connect_pinned(host, port, deadline):
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        address = None
    local = _local_address(address) if address is not None else host == "localhost" or host.endswith(".local")
    rows = _resolve(host, port, deadline)
    loopback_only = (address is not None and address.is_loopback) or host == "localhost"
    approved = []
    for row in rows:
        address = ipaddress.ip_address(row[-1][0])
        if _address_allowed(address, local=local) and loopback_only == address.is_loopback:
            approved.append(row)
    if not approved:
        raise McpError("mcp_endpoint_invalid")
    for family, kind, protocol, _, peer in approved:
        timeout = min(3, _remaining(deadline))
        connection = socket.socket(family, kind, protocol)
        try:
            connection.settimeout(timeout)
            connection.connect(peer)
            return connection
        except OSError:
            connection.close()
    raise McpError("mcp_endpoint_unreachable")


def _strict_json(data: bytes):
    def reject(_):
        raise ValueError()

    return json.loads(data.decode("utf-8"), parse_constant=reject)


@dataclass(frozen=True)
class HttpResult:
    status: int
    headers: dict[str, str]
    data: dict | None


class _GuardRejected(Exception):
    """Keep task/authority failures distinct from socket and protocol errors."""


class McpHttp:
    """Direct network access to the configured origin, with no redirects or proxies."""

    def request(self, method, url, *, headers=None, body=None, deadline, guard=None, rpc_id=None):
        parts = urlsplit(canonical_url(url, query=True))
        secure = parts.scheme == "https"
        port = parts.port or (443 if secure else 80)
        connection_type = http.client.HTTPSConnection if secure else http.client.HTTPConnection
        connection = connection_type(parts.hostname, port, timeout=min(3, _remaining(deadline)))
        connection._create_connection = lambda *_: _connect_pinned(parts.hostname, port, deadline)
        target = parts.path + ("?" + parts.query if parts.query else "")
        timer = None

        def check():
            if guard is not None:
                try:
                    guard()
                except Exception as exc:
                    raise _GuardRejected(exc) from None

        try:
            check()
            connection.connect()
            transport = connection.sock
            timer = threading.Timer(_remaining(deadline), self._interrupt, args=(transport,))
            timer.daemon = True
            timer.start()
            transport.settimeout(min(3, _remaining(deadline)))
            check()
            connection.request(method, target, body=body, headers={
                "Accept-Encoding": "identity", "Connection": "close", **(headers or {}),
            })
            # One request per socket. HTTPConnection.getresponse() closes its
            # socket immediately on a Connection: close response, before the
            # body is read. Keep it until bounded reading finishes.
            with http.client.HTTPResponse(transport, method=method) as response:
                response.begin()
                result_headers = {key.lower(): value for key, value in response.getheaders()}
                if response.status in (401, 403, 404, 405, 202, 204) or 300 <= response.status < 400 or response.status >= 500:
                    data = None
                else:
                    data = self._read(response, transport, deadline, rpc_id)
                check()
                return HttpResult(response.status, result_headers, data)
        except _GuardRejected as denied:
            raise denied.args[0] from None
        except (OSError, ssl.SSLError, http.client.HTTPException):
            raise McpError("mcp_endpoint_unreachable") from None
        except (ValueError, UnicodeError, RecursionError) as exc:
            if isinstance(exc, McpError):
                raise
            raise McpError("mcp_protocol_unsupported") from None
        finally:
            if timer is not None:
                timer.cancel()
            connection.close()

    @staticmethod
    def _interrupt(transport):
        try:
            transport.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass

    @staticmethod
    def _read(response, transport, deadline, rpc_id):
        mime = response.getheader("Content-Type", "").split(";", 1)[0].strip().lower()
        streamed = mime == "text/event-stream" and rpc_id is not None
        if mime != "application/json" and not streamed:
            return None
        buffer = bytearray()
        events = []
        received = 0
        while True:
            transport.settimeout(min(3, _remaining(deadline)))
            block = response.read1(4096)
            if not block:
                break
            received += len(block)
            if received > _MAX_BYTES:
                raise McpError("mcp_response_too_large")
            buffer.extend(block)
            if streamed:
                while (newline := buffer.find(b"\n")) >= 0:
                    line = bytes(buffer[:newline]).removesuffix(b"\r")
                    del buffer[:newline + 1]
                    if line.startswith(b"data:"):
                        events.append(line[5:].removeprefix(b" "))
                    elif not line and events:
                        payload = _strict_json(b"\n".join(events))
                        events.clear()
                        if isinstance(payload, dict) and type(payload.get("id")) is int and payload["id"] == rpc_id:
                            return payload
        if streamed or not buffer:
            return None
        result = _strict_json(buffer)
        return result if isinstance(result, dict) else None


_REFS = {"$ref", "$dynamicRef", "$recursiveRef"}


def _inline_schema(value) -> bool:
    if isinstance(value, list):
        return all(_inline_schema(item) for item in value)
    if isinstance(value, dict):
        return not _REFS.intersection(value) and all(_inline_schema(item) for item in value.values())
    return True


def _wire_tool(item: dict) -> dict:
    if (not isinstance(item, dict) or not isinstance(item.get("name"), str)
            or not _NAME.fullmatch(item["name"])):
        raise McpError("mcp_tools_unavailable")
    schema = item.get("inputSchema")
    if not isinstance(schema, dict) or schema.get("type") != "object":
        raise McpError("mcp_tools_unavailable")
    annotations = item.get("annotations")
    read_only = (isinstance(annotations, dict) and annotations.get("readOnlyHint") is True
                 and annotations.get("destructiveHint") is not True)
    try:
        if len(json.dumps(schema, allow_nan=False).encode()) > 12_000 or not _inline_schema(schema):
            schema = {}
        else:
            Draft202012Validator.check_schema(schema)
    except (SchemaError, ValueError, RecursionError):
        schema = {}
    title = item.get("title")
    description = item.get("description")
    return {
        "name": item["name"],
        "title": title[:128] if isinstance(title, str) else item["name"],
        "description": description[:900] if isinstance(description, str) else "",
        "read_only": bool(schema) and read_only,
        "input_schema": schema,
    }


class McpClient:
    """One connection lifecycle for discovery and an optional approved tool call."""

    def __init__(self, endpoint, *, http=None, token=None, deadline=None, guard=None):
        self.endpoint = canonical_url(endpoint)
        self.http = http or McpHttp()
        self.token = token
        self.deadline = deadline if deadline is not None else monotonic() + 10
        self.guard = guard
        self.version = MODERN_VERSION
        self.session_id = ""
        self._counter = 0
        self.server_name = ""

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.session_id:
            try:
                if self.guard is not None:
                    self.guard()
                self.http.request("DELETE", self.endpoint, headers=self._headers(),
                                  deadline=min(self.deadline, monotonic() + 1), guard=self.guard)
            except Exception:
                # Revocation and cancellation apply to the housekeeping request,
                # whose failure must not mask the original operation outcome.
                pass

    def _headers(self):
        headers = {"Accept": "application/json, text/event-stream", "MCP-Protocol-Version": self.version}
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
        if self.token is not None:
            headers["Authorization"] = "Bearer " + self.token
        return headers

    def _rpc(self, method, params=None, *, notification=False):
        self._counter += 1
        headers = {**self._headers(), "Content-Type": "application/json"}
        if method == "initialize":
            del headers["MCP-Protocol-Version"]
        envelope = {"jsonrpc": "2.0", "method": method}
        if not notification:
            envelope["id"] = self._counter
        params = dict(params or {})
        if self.version == MODERN_VERSION:
            headers["Mcp-Method"] = method
            if method == "tools/call":
                headers["Mcp-Name"] = params["name"]
            elif method == "resources/read":
                headers["Mcp-Name"] = params["uri"]
            params["_meta"] = {
                "io.modelcontextprotocol/protocolVersion": self.version,
                "io.modelcontextprotocol/clientInfo": {"name": "Alphonse", "version": "2"},
                "io.modelcontextprotocol/clientCapabilities": {},
            }
        envelope["params"] = params
        try:
            body = json.dumps(envelope, allow_nan=False, ensure_ascii=True).encode()
        except (ValueError, TypeError, RecursionError):
            raise McpError("mcp_tool_arguments_invalid") from None
        if len(body) > 24_000:
            raise McpError("mcp_tool_arguments_invalid")
        response = self.http.request("POST", self.endpoint, headers=headers, body=body,
                                     deadline=self.deadline, guard=self.guard,
                                     rpc_id=None if notification else self._counter)
        if response.status == 401:
            challenge = response.headers.get("www-authenticate", "")
            metadata = re.search(r'\bresource_metadata="([^"]{1,2048})"', challenge, re.IGNORECASE)
            raise McpError("mcp_signin_required", status=401, resource_metadata=metadata[1] if metadata else "")
        if response.status == 404 and not self.session_id:
            raise McpError("mcp_endpoint_not_found", status=404)
        if response.status in (403, 404) or response.status >= 500 or 300 <= response.status < 400:
            raise McpError("mcp_server_unavailable", status=response.status)
        if notification and response.status in (200, 202, 204):
            return {}
        wire = response.data
        if (not isinstance(wire, dict) or wire.get("jsonrpc") != "2.0"
                or type(wire.get("id")) is not int or wire["id"] != self._counter):
            raise McpError("mcp_protocol_unsupported", status=response.status)
        if isinstance(wire.get("error"), dict):
            error = wire["error"]
            data = error.get("data")
            versions = data.get("supported") if isinstance(data, dict) else None
            reason = "mcp_rpc_error" if method == "tools/call" else "mcp_protocol_unsupported"
            raise McpError(reason, status=response.status, rpc_code=error.get("code"),
                           versions=tuple(version for version in versions[:12] if isinstance(version, str))
                           if isinstance(versions, list) else ())
        if response.status != 200 or not isinstance(wire.get("result"), dict):
            raise McpError("mcp_protocol_unsupported", status=response.status)
        if self.token is not None:
            result_text = json.dumps(wire["result"], ensure_ascii=True)
            if (json.dumps(self.token) in result_text or "Bearer " + self.token in result_text
                    or len(self.token) >= 8 and self.token in result_text):
                raise McpError("mcp_credential_echo")
        if method == "initialize":
            session = response.headers.get("mcp-session-id", "")
            if not re.fullmatch(r"[!-~]{0,192}", session):
                raise McpError("mcp_protocol_unsupported")
            self.session_id = session
        return wire["result"]

    def discover(self, *, include_assist_snapshot=False) -> list[dict]:
        first = None
        try:
            info = self._rpc("server/discover")
        except McpError as exc:
            # Older SDKs can report unknown methods as invalid parameters.
            if (exc.rpc_code == -32022 and not _LEGACY_VERSIONS.intersection(exc.versions)
                    or exc.status not in (400, 405) and exc.rpc_code not in (-32601, -32602, -32022)):
                raise
            # Some early stateless implementations omit the optional discovery route.
            if exc.rpc_code == -32601:
                try:
                    first = self._rpc("tools/list")
                except McpError as probe:
                    if probe.status == 401:
                        raise
                    if probe.status not in (400, 405) and probe.rpc_code not in (-32601, -32600, -32000):
                        raise
            info = {} if first is not None else self._initialize()
        metadata = info.get("_meta")
        identity = metadata.get("io.modelcontextprotocol/serverInfo") if isinstance(metadata, dict) else None
        if identity is None:
            identity = info.get("serverInfo")
        if isinstance(identity, dict):
            name = identity.get("title") or identity.get("name")
            if isinstance(name, str) and name.strip():
                self.server_name = name.strip()[:80]
        tools = {}
        cursor = None
        seen = set()
        for _ in range(6):
            page = first if first is not None else self._rpc("tools/list", {"cursor": cursor} if cursor else {})
            first = None
            items = page.get("tools")
            if not isinstance(items, list) or len(items) + len(tools) > 96:
                raise McpError("mcp_tools_unavailable")
            for item in items:
                tool = _wire_tool(item)
                if tool["name"] in tools:
                    raise McpError("mcp_tools_unavailable")
                tools[tool["name"]] = tool
            cursor = page.get("nextCursor")
            if cursor in (None, ""):
                capabilities = info.get("capabilities")
                if (include_assist_snapshot and isinstance(identity, dict) and identity.get("name") == "home-assistant"
                        and isinstance(capabilities, dict) and isinstance(capabilities.get("resources"), dict)
                        and self._has_assist_snapshot()):
                    tools[ASSIST_SNAPSHOT_URI] = {
                        "name": ASSIST_SNAPSHOT_URI,
                        "title": "Home Assistant sensor snapshot",
                        "description": "Read current values and units from sensors exposed to Home Assistant Assist.",
                        "read_only": True,
                        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
                    }
                return list(tools.values())
            if not isinstance(cursor, str) or len(cursor) > 1024 or cursor in seen:
                break
            seen.add(cursor)
        raise McpError("mcp_tools_unavailable")

    def _has_assist_snapshot(self):
        page = self._rpc("resources/list")
        resources = page.get("resources")
        if (page.get("resultType") not in (None, "complete") or not isinstance(resources, list)
                or page.get("nextCursor") not in (None, "")):
            return False
        matches = [item for item in resources if isinstance(item, dict) and item.get("uri") == ASSIST_SNAPSHOT_URI]
        return len(matches) == 1 and matches[0].get("mimeType") == ASSIST_SNAPSHOT_MIME

    def read_assist_snapshot(self):
        result = self._rpc("resources/read", {"uri": ASSIST_SNAPSHOT_URI})
        contents = result.get("contents")
        if (result.get("resultType") not in (None, "complete") or not isinstance(contents, list)
                or len(contents) != 1 or not isinstance(contents[0], dict)
                or contents[0].get("uri") != ASSIST_SNAPSHOT_URI or contents[0].get("mimeType") != ASSIST_SNAPSHOT_MIME
                or "blob" in contents[0] or not isinstance(contents[0].get("text"), str)):
            raise McpError("mcp_tool_result_unavailable", status=200)
        return {"structuredContent": {"result": contents[0]["text"]}}

    def _initialize(self) -> dict:
        self.version = "2025-11-25"
        result = self._rpc("initialize", {
            "protocolVersion": self.version, "capabilities": {}, "clientInfo": {"name": "Alphonse", "version": "2"},
        })
        negotiated = result.get("protocolVersion")
        if not isinstance(negotiated, str) or negotiated not in _LEGACY_VERSIONS:
            raise McpError("mcp_protocol_unsupported")
        self.version = negotiated
        self._rpc("notifications/initialized", notification=True)
        return result

    def call(self, name: str, arguments: dict, *, allow_empty=False) -> dict:
        result = self._rpc("tools/call", {"name": name, "arguments": arguments})
        bounded = {}
        if isinstance(result.get("structuredContent"), dict):
            bounded["structuredContent"] = result["structuredContent"]
        if isinstance(result.get("content"), list):
            texts = [item["text"] for item in result["content"] if isinstance(item, dict)
                     and item.get("type") == "text" and isinstance(item.get("text"), str)]
            if texts:
                bounded["content"] = texts
        rejected, provider_code = control_error(bounded) if expected_power_state(name) else (False, None)
        if rejected or result.get("isError") not in (False, None):
            raise McpError("mcp_tool_failed", status=200, provider_code=provider_code)
        if result.get("resultType") not in (None, "complete"):
            raise McpError("mcp_tool_result_unavailable", status=200)
        live_context = is_live_context(name)
        limit = _MAX_BYTES if live_context else 20_000
        if (not bounded and (not allow_empty or result.get("content") != [])
                or len(json.dumps(bounded, ensure_ascii=not live_context).encode()) > limit):
            raise McpError("mcp_tool_result_unavailable", status=200)
        return bounded
