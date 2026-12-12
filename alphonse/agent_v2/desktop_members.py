"""Opt-in local member access. The owner and member sockets never share dispatch."""

from __future__ import annotations

import json
import os
from pathlib import Path
import pwd
import secrets
import socket
import stat
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone

from .household_context import HouseholdContextError
from .household_context_settings import member_preferences
from .database import transaction
from .users import V2User

_DENIED = "member_access_unavailable"
_ANSWER_FAILED = "member_answer_unavailable"
_GRANT_SECONDS = 8 * 60 * 60


def _require(ok):
    if not ok:
        raise PermissionError(_DENIED)


def _private_database(path):
    # An untraversable owner directory also covers SQLite WAL, SHM and
    # replacement files. Do not change the permissions of user-owned paths.
    try:
        db = Path(path).expanduser().resolve(strict=True)
        info = db.stat()
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid():
            return False
        for parent in db.parents:
            info = parent.stat()
            if info.st_uid == os.getuid() and not info.st_mode & 0o011:
                return True
    except (OSError, RuntimeError):
        pass
    return False


def _uid(login):
    _require(isinstance(login, str) and login and "\0" not in login)
    try:
        account = pwd.getpwnam(login)
        # The supported path requires a normal private interactive login.
        minimum_uid = 501 if sys.platform == "darwin" else 1000
        _require(account.pw_name == login and minimum_uid <= account.pw_uid < 65534
                 and account.pw_uid != os.getuid() and not login.startswith("_")
                 and account.pw_shell in {"/bin/sh", "/bin/bash", "/bin/zsh", "/bin/fish",
                                          "/bin/tcsh", "/bin/ksh", "/usr/bin/bash", "/usr/bin/fish"}
                 and pwd.getpwuid(account.pw_uid).pw_name == login)
        return account.pw_uid
    except (KeyError, OverflowError, ValueError):
        raise PermissionError(_DENIED) from None


@dataclass
class _Grant:
    owner: V2User
    member: V2User
    login: str
    uid: int
    expires: float = field(default_factory=lambda: time.time() + _GRANT_SECONDS)
    deadline: float = field(default_factory=lambda: time.monotonic() + _GRANT_SECONDS)
    session: str = field(default="", repr=False)

    def summary(self):
        return {"status": "active", "login": self.login, "owner_uid": os.getuid(),
                "owner_login": pwd.getpwuid(os.getuid()).pw_name,
                "expires_at": datetime.fromtimestamp(self.expires, timezone.utc).isoformat()}


class DesktopMembers:
    def __init__(self, ipc):
        self.ipc = ipc
        self.path = Path(f"/tmp/alphonse-members-{os.getuid()}/v1.sock")
        self._lock = threading.Condition()
        self._grants: dict[int, _Grant] = {}
        self._busy: set[int] = set()
        self._listener = None
        self._handlers = set()

    @property
    def users(self):
        return self.ipc.daemon.runtime.user_store

    def _owner(self):
        _require(self.ipc._accepting_handlers and self.ipc.experimental_owner_ingress
                 and self.ipc.daemon.experimental_owner_only is True)
        owner = self.users.admin_user()
        _require(owner and owner.is_active and owner.role in {"owner", "admin"})
        return owner

    def _validate(self, grant):
        _require(self._grants.get(grant.uid) is grant and _private_database(self.users.db_path)
                 and self._owner() == grant.owner
                 and time.time() < grant.expires and time.monotonic() < grant.deadline
                 and _uid(grant.login) == grant.uid
                 and self.users.get_user(grant.member.user_id) == grant.member)

    def manage(self, params):
        """Only called on the verified owner socket."""
        with self._lock:
            owner = self._owner()
            _require(isinstance(params, dict) and params.get("user") == owner.user_id)
            action = params.get("action")
            _require(action in ("grant", "status", "revoke")
                     and set(params) == ({"action", "user", "member", "login"} if action == "grant"
                                         else {"action", "user", "member"}))
            member = params["member"]
            _require(isinstance(member, str) and member and member != owner.user_id
                     and "/" not in member and member not in {".", ".."})
            prior = next((g for g in self._grants.values() if g.member.user_id == member), None)
            if action == "grant":
                if not _private_database(self.users.db_path):
                    raise PermissionError("member_private_storage_required")
                actor = self.users.get_user(member)
                _require(actor and actor.is_active and actor.role == "member")
                uid = _uid(params["login"])
                existing = self._grants.get(uid)
                if existing and existing is not prior:
                    try:
                        self._validate(existing)
                    except PermissionError:
                        del self._grants[uid]
                    else:
                        raise PermissionError(_DENIED)
                if self._listener is None:
                    self._start()
                if prior:
                    del self._grants[prior.uid]
                grant = _Grant(owner, actor, params["login"], uid)
                self._grants[uid] = grant
                return grant.summary()
            if prior:
                if action == "status":
                    try:
                        self._validate(prior)
                        return prior.summary()
                    except PermissionError:
                        pass
                del self._grants[prior.uid]
            return {"status": "unavailable"}

    def _start(self):
        # The parent is private for writes. A pre-existing foreign directory,
        # symlink or listener must never be removed or followed.
        root = self.path.parent
        try:
            root.mkdir(mode=0o711)
        except FileExistsError:
            pass
        else:
            root.chmod(0o711)
        info = root.lstat()
        _require(stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid()
                 and stat.S_IMODE(info.st_mode) == 0o711)
        if self.path.is_symlink() or self.path.exists():
            info = self.path.lstat()
            _require(stat.S_ISSOCK(info.st_mode) and info.st_uid == os.getuid())
            with socket.socket(socket.AF_UNIX) as probe:
                probe.settimeout(0.2)
                try:
                    probe.connect(str(self.path))
                except ConnectionRefusedError:
                    self.path.unlink()
                else:
                    raise PermissionError(_DENIED)
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            listener.bind(str(self.path))
            self._identity = self.path.stat().st_ino
            os.chmod(self.path, 0o622)
            listener.listen(8)
            listener.settimeout(0.5)
            self._listener = listener
            thread = threading.Thread(target=self._serve, args=(listener,), daemon=True)
            thread.start()
        except BaseException:
            self._listener = None
            listener.close()
            raise

    def _serve(self, listener):
        try:
            while True:
                with self._lock:
                    if self._listener is not listener:
                        return
                    if not self._grants or all(time.time() >= grant.expires or
                                               time.monotonic() >= grant.deadline
                                               for grant in self._grants.values()):
                        self.stop()
                        return
                try:
                    conn, _ = listener.accept()
                except socket.timeout:
                    continue
                except OSError:
                    return
                try:
                    uid = self.ipc._peer_uid(conn)
                    with self._lock:
                        _require(self._listener is listener and uid in self._grants
                                 and len(self._handlers) < 16)
                        grant = self._grants[uid]
                        handler = threading.Thread(target=self._handle, args=(conn, grant), daemon=True)
                        self._handlers.add(handler)
                        try:
                            handler.start()
                        except RuntimeError:
                            self._handlers.remove(handler)
                            raise
                except Exception:
                    conn.close()
        finally:
            with self._lock:
                if self._listener is listener:
                    self.stop()

    def stop(self):
        with self._lock:
            self._grants.clear()
            if self._listener is not None:
                self._listener.close()
                self._listener = None
                try:
                    if self.path.lstat().st_ino == self._identity:
                        self.path.unlink()
                except FileNotFoundError:
                    pass

    def wait_quiescent(self, timeout=None):
        with self._lock:
            return self._lock.wait_for(lambda: not self._handlers, timeout=timeout)

    def _handle(self, conn, grant):
        try:
            with conn:
                conn.settimeout(5)
                try:
                    with conn.makefile("rb") as stream:
                        line = stream.readline(128 * 1024)
                    _require(line.endswith(b"\n"))
                    request = json.loads(line)
                    _require(isinstance(request, dict) and request.get("version") == 1
                             and set(request) == {"version", "request_id", "method", "params"}
                             and isinstance(request["params"], dict))
                    self._dispatch(conn, grant, request["method"], request["params"])
                except Exception as exc:
                    code = _DENIED
                    if isinstance(exc, HouseholdContextError) and exc.status == "conflict":
                        code = "household_context_revision_conflict"
                    elif type(exc) is ValueError and exc.args == (_ANSWER_FAILED,):
                        code = _ANSWER_FAILED
                    conn.sendall((json.dumps({"ok": False, "error": code}) + "\n").encode())
        except OSError:
            pass
        finally:
            with self._lock:
                self._handlers.discard(threading.current_thread())
                self._lock.notify_all()

    def _dispatch(self, conn, grant, method, params):
        def valid():
            with self._lock:
                self._validate(grant)
                _require(grant.session and params.get("session") == grant.session
                         and params.get("user") == grant.member.user_id)

        def send(result):
            conn.sendall((json.dumps({"ok": True, "result": result}) + "\n").encode())

        identity = {"user", "session"}
        with self._lock:
            if method == "member_open" and not params:
                self._validate(grant)
                grant.session = secrets.token_hex(32)
                send({"user": grant.member.user_id, "display_name": grant.member.display_name,
                      "session": grant.session, "expires_at": grant.summary()["expires_at"]})
                return
            valid()
            if method == "member_status" and set(params) == identity:
                send({"status": "active"})
                return
            if method == "member_close" and set(params) == identity:
                grant.session = ""
                send({"status": "closed"})
                return
            if method == "member_context":
                result = member_preferences(self.users, {k: v for k, v in params.items() if k != "session"},
                                            grant.member, valid)
                valid()
                send(result)
                return
            _require(method == "member_ask" and set(params) == identity | {"prompt"}
                     and isinstance(params["prompt"], str) and params["prompt"].strip()
                     and grant.uid not in self._busy)
            self._busy.add(grant.uid)
        # Never hold the permission lock across inference. Closing or rotating
        # this session invalidates the running turn, including final publication.
        try:
            from .member_conversation import answer_member

            def publish(answer, recheck):
                with self._lock:
                    valid()
                    with transaction(self.users.db_path, immediate=True) as db:
                        recheck(db)
                        valid()
                        send({"answer": answer})

            answer_member(self.ipc.daemon.runtime, grant.member.user_id, params["prompt"], valid, publish)
        except Exception:
            valid()
            raise ValueError(_ANSWER_FAILED) from None
        finally:
            with self._lock:
                self._busy.discard(grant.uid)
