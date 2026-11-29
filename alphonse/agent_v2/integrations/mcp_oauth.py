"""Origin-bound MCP OAuth discovery and local browser callback."""
from __future__ import annotations

import base64
from dataclasses import dataclass
import hashlib
from http.server import BaseHTTPRequestHandler
import os
import secrets
import sys
import threading
from time import monotonic, time
from urllib.parse import parse_qs, urlencode, urljoin, urlsplit
import webbrowser

from .mcp_client import McpError, canonical_url, origin
from .oauth_loopback import _TrackedHTTPServer


_CALLBACK = "/mcp/oauth/callback"
_ERROR = "mcp_authorization_unsupported"


@dataclass(frozen=True)
class OAuthEndpoints:
    authorization: str
    token: str
    resource: str


def _same_origin(base, value, *, relative=False):
    if not isinstance(value, str) or not value:
        raise McpError(_ERROR)
    candidate = canonical_url(urljoin(base, value) if relative else value)
    if origin(candidate) != origin(base):
        raise McpError(_ERROR)
    return candidate


def discover_oauth(http, endpoint, metadata_url, *, deadline, guard):
    """Use RFC 9728/RFC 8414 on the entered origin, including HA's root resource."""
    root = origin(endpoint)
    if metadata_url:
        first = _same_origin(endpoint, metadata_url)
        locations = (first,)
    else:
        path = urlsplit(endpoint).path
        locations = tuple(dict.fromkeys((root + "/.well-known/oauth-protected-resource" + (path if path != "/" else ""),
                                         root + "/.well-known/oauth-protected-resource")))
    issuer = root + "/"
    resource = endpoint
    for location in locations:
        response = http.request("GET", location, headers={"Accept": "application/json"}, deadline=deadline, guard=guard)
        if response.status == 404 and not metadata_url:
            continue
        if response.status != 200 or not isinstance(response.data, dict):
            raise McpError(_ERROR)
        resource = _same_origin(endpoint, response.data.get("resource"))
        if resource not in (endpoint, root + "/"):
            raise McpError(_ERROR)
        # Legacy Home Assistant expects the instance URL without a trailing slash.
        if resource == root + "/":
            resource = root
        issuers = response.data.get("authorization_servers")
        if not isinstance(issuers, list) or len(issuers) != 1:
            raise McpError(_ERROR)
        issuer = _same_origin(endpoint, issuers[0])
        break
    metadata = root + "/.well-known/oauth-authorization-server" + urlsplit(issuer).path.rstrip("/")
    response = http.request("GET", metadata, headers={"Accept": "application/json"}, deadline=deadline, guard=guard)
    if response.status != 200 or not isinstance(response.data, dict):
        raise McpError(_ERROR)
    info = response.data
    methods = info.get("code_challenge_methods_supported")
    token_auth = info.get("token_endpoint_auth_methods_supported", [])
    if (not isinstance(methods, list) or "S256" not in methods
            or not isinstance(token_auth, list) or "none" not in token_auth
            or ("issuer" in info and _same_origin(endpoint, info["issuer"]) != issuer)):
        raise McpError(_ERROR)
    return OAuthEndpoints(
        authorization=_same_origin(endpoint, info.get("authorization_endpoint"), relative=True),
        token=_same_origin(endpoint, info.get("token_endpoint"), relative=True),
        resource=resource,
    )


@dataclass(frozen=True)
class OAuthAttempt:
    endpoints: OAuthEndpoints
    redirect_uri: str
    client_id: str
    state: str
    verifier: str

    @classmethod
    def build(cls, endpoints, redirect_uri):
        # For instance-local OAuth/IndieAuth without pre-registration, the native
        # client's own callback origin is also its public client identifier.
        client_id = os.environ.get("ALPHONSE_MCP_OAUTH_CLIENT_ID") or origin(redirect_uri) + "/"
        return cls(endpoints, redirect_uri, client_id, secrets.token_urlsafe(32), secrets.token_urlsafe(48))

    @property
    def authorization_url(self):
        challenge = base64.urlsafe_b64encode(hashlib.sha256(self.verifier.encode()).digest()).decode().rstrip("=")
        return self.endpoints.authorization + "?" + urlencode({
            "response_type": "code", "client_id": self.client_id, "redirect_uri": self.redirect_uri,
            "state": self.state, "code_challenge": challenge, "code_challenge_method": "S256",
            "resource": self.endpoints.resource,
        })

    def exchange(self, http, code, *, deadline, guard):
        return _token_request(http, self.endpoints.token, {
            "grant_type": "authorization_code", "client_id": self.client_id, "redirect_uri": self.redirect_uri,
            "code": code, "code_verifier": self.verifier, "resource": self.endpoints.resource,
        }, deadline=deadline, guard=guard)


def refresh(http, endpoint, credentials, *, deadline, guard):
    token_url = _same_origin(endpoint, credentials.get("token_endpoint"))
    resource = credentials.get("resource")
    _same_origin(endpoint, resource)
    refresh_token = credentials.get("refresh_token")
    if not _token(refresh_token):
        raise McpError("mcp_signin_failed")
    fresh = _token_request(http, token_url, {
        "grant_type": "refresh_token", "client_id": credentials["client_id"], "refresh_token": refresh_token,
        "resource": resource,
    }, deadline=deadline, guard=guard)
    return {**credentials, **fresh}


def _token(value) -> bool:
    return (isinstance(value, str) and 0 < len(value) <= 8192
            and all(33 <= ord(char) <= 126 for char in value))


def _token_request(http, url, fields, *, deadline, guard):
    response = http.request("POST", url, headers={
        "Accept": "application/json", "Content-Type": "application/x-www-form-urlencoded",
    }, body=urlencode(fields).encode(), deadline=deadline, guard=guard)
    data = response.data
    if response.status != 200 or not isinstance(data, dict):
        raise McpError("mcp_signin_failed")
    token = data.get("access_token")
    token_type = data.get("token_type")
    lifetime = data.get("expires_in")
    if (not _token(token) or not isinstance(token_type, str) or token_type.lower() != "bearer"
            or type(lifetime) is not int or not 1 <= lifetime <= 366 * 24 * 3600):
        raise McpError("mcp_signin_failed")
    result = {"access_token": token, "expires_at": str(int(time()) + lifetime)}
    if data.get("refresh_token") is not None:
        if not _token(data["refresh_token"]):
            raise McpError("mcp_signin_failed")
        result["refresh_token"] = data["refresh_token"]
    return result


def open_browser(url):
    if sys.platform == "darwin":
        from subprocess import DEVNULL, TimeoutExpired, run
        try:
            return run(["/usr/bin/open", url], stdin=DEVNULL, stdout=DEVNULL, stderr=DEVNULL,
                       check=False, timeout=4).returncode == 0
        except TimeoutExpired:
            return False
    return webbrowser.open(url, new=2, autoraise=True)


class McpBrowserCallback:
    def __init__(self, complete):
        self._complete = complete
        self._lock = threading.RLock()
        self._server = None
        self._stopped = False

    def listen(self):
        with self._lock:
            if self._stopped:
                raise McpError("mcp_server_unavailable")
            if self._server is None:
                self._server = self._start()
            return f"http://127.0.0.1:{self._server.server_port}{_CALLBACK}"

    def _start(self):
        complete = self._complete

        class Handler(BaseHTTPRequestHandler):
            def setup(self):
                self.request.settimeout(3)
                super().setup()

            def log_message(self, *_):
                pass

            def do_GET(self):
                ok = False
                if len(self.path) <= 8192 and self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}":
                    try:
                        uri = urlsplit(self.path)
                        params = parse_qs(uri.query, max_num_fields=12, strict_parsing=True)
                        if uri.path == _CALLBACK and not (uri.scheme or uri.netloc or uri.fragment):
                            state, = params.get("state", ())
                            if "error" in params and "code" not in params:
                                ok = complete(state, None)
                            else:
                                code, = params.get("code", ())
                                ok = complete(state, code) if _token(code) else False
                    except (ValueError, PermissionError):
                        pass
                self.send_response(200 if ok else 400)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Referrer-Policy", "no-referrer")
                self.end_headers()
                self.wfile.write(
                    b"Sign-in complete. Return to Alphonse to review tool access." if ok
                    else b"Sign-in could not be completed. Return to Alphonse to try again."
                )

        try:
            server = _TrackedHTTPServer(("127.0.0.1", 0), Handler)
            try:
                threading.Thread(target=lambda: server.serve_forever(poll_interval=.2),
                                 daemon=True, name="alphonse-mcp-oauth").start()
            except RuntimeError:
                server.server_close()
                raise
        except (OSError, RuntimeError):
            raise McpError("mcp_browser_unavailable") from None
        return server

    def stop(self):
        with self._lock:
            self._stopped = True
            if self._server is not None:
                self._server.shutdown()
                self._server.server_close()

    def wait_quiescent(self, timeout=None):
        with self._lock:
            server = self._server
        return server is None or server.wait_quiescent(timeout)
