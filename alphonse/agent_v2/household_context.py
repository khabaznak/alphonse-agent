"""Durable household guidance and private member preferences.

Callers must pass the identity established by trusted ingress. This store uses
the canonical member records in the same database transaction for authorization.
A saved revision is evidence of persistence. A conversation receipt is needed
to establish which material the worker used.
"""

from __future__ import annotations

import json
import os
import sqlite3
import stat
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from pathlib import Path
from typing import Callable, Generic, Iterator, Literal, TypeVar

from alphonse.agent_v2.agent_config import (
    GLOBAL_CONTEXT_FILE,
    PHILOSOPHY_FILE,
    default_agent_config_dir,
    packaged_agent_config_dir,
)
from alphonse.agent_v2.database import transaction
from alphonse.agent_v2.users import USER_CONTEXT_FILENAME, V2UserStore

# Bound the data eligible for the routine prompt to a small byte contribution.
# Long notes have an independent lookup path and are stored intact.
INTERACTION_DEFAULTS_MAX_BYTES = 1024
PREFERENCE_MAX_BYTES = {
    "address_name": 128,
    "language": 64,
    "communication": 512,
    "accessibility": 256,
}
_LEGACY_FILES = (GLOBAL_CONTEXT_FILE, PHILOSOPHY_FILE, "CoreContext.md")
_EMPTY_HEADINGS = {
    GLOBAL_CONTEXT_FILE: "# Global Context",
    PHILOSOPHY_FILE: "# Philosophy",
    "CoreContext.md": "# Core Context",
    USER_CONTEXT_FILENAME: "# User Context",
}


class HouseholdContextError(ValueError):
    def __init__(self, status: Literal["denied", "unavailable", "conflict", "invalid"], code: str):
        self.status = status
        self.code = code
        super().__init__(code)


@dataclass(frozen=True)
class HouseholdNote:
    title: str
    content: str


@dataclass(frozen=True)
class HouseholdPerson:
    person_id: str
    name: str
    kind: Literal["person", "pet"] = "person"
    user_id: str | None = None


@dataclass(frozen=True)
class HouseholdRelationship:
    """Describe object_person from the perspective of subject_person."""

    relationship_id: str
    subject_person_id: str
    label: str
    object_person_id: str


@dataclass(frozen=True)
class HouseholdProfile:
    interaction_defaults: str = ""
    notes: tuple[HouseholdNote, ...] = ()
    people: tuple[HouseholdPerson, ...] = ()
    relationships: tuple[HouseholdRelationship, ...] = ()


@dataclass(frozen=True)
class MemberPreferences:
    address_name: str = ""
    language: str = ""
    communication: str = ""
    accessibility: str = ""


_Value = TypeVar("_Value", str, HouseholdProfile, MemberPreferences)


@dataclass(frozen=True)
class ContextRecord(Generic[_Value]):
    status: Literal["missing", "available", "saved"]
    revision: int
    value: _Value | None = None


@dataclass(frozen=True)
class RecoverySource:
    origin: Literal["workspace", "legacy"]
    name: str
    status: Literal["missing", "stock", "populated", "unavailable"]
    content: str | None = None


@dataclass(frozen=True)
class RecoveryPreview:
    household_revision: int
    source_revision: str
    sources: tuple[RecoverySource, ...]
    conflicts: tuple[str, ...]


@dataclass(frozen=True)
class PreferenceRecoveryPreview:
    preference_revision: int
    source_revision: str
    sources: tuple[RecoverySource, ...]
    conflicts: tuple[str, ...]


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _required_revision(revision: int) -> None:
    if type(revision) is not int or revision < 0:
        raise HouseholdContextError("invalid", "household_context_revision_invalid")


def _required_source_revision(revision: str) -> None:
    if (not isinstance(revision, str) or len(revision) != 64
            or any(char not in "0123456789abcdef" for char in revision)):
        raise HouseholdContextError("invalid", "household_context_source_revision_invalid")


def _text(value: str, field: str, *, required: bool = False, max_bytes: int | None = None) -> None:
    if not isinstance(value, str) or (required and not value.strip()) or "\x00" in value:
        raise HouseholdContextError("invalid", f"household_context_{field}_invalid")
    try:
        size = len(value.encode("utf-8"))
    except UnicodeEncodeError as error:
        raise HouseholdContextError("invalid", f"household_context_{field}_invalid") from error
    if max_bytes is not None and size > max_bytes:
        raise HouseholdContextError("invalid", f"household_context_{field}_too_long")


def _profile_payload(profile: HouseholdProfile) -> str:
    if not isinstance(profile, HouseholdProfile):
        raise HouseholdContextError("invalid", "household_context_profile_invalid")
    _text(profile.interaction_defaults, "interaction_defaults", max_bytes=INTERACTION_DEFAULTS_MAX_BYTES)
    collections = ((profile.notes, HouseholdNote), (profile.people, HouseholdPerson),
                   (profile.relationships, HouseholdRelationship))
    if any(not isinstance(items, tuple) or any(not isinstance(item, item_type) for item in items)
           for items, item_type in collections):
        raise HouseholdContextError("invalid", "household_context_profile_invalid")
    people = set()
    accounts = set()
    relations = set()
    for note in profile.notes:
        _text(note.title, "note_title", required=True)
        _text(note.content, "note_content")
    for person in profile.people:
        _text(person.person_id, "person_id", required=True)
        _text(person.name, "name", required=True)
        if person.kind not in ("person", "pet") or person.person_id in people:
            raise HouseholdContextError("invalid", "household_context_person_invalid")
        people.add(person.person_id)
        if person.user_id is not None:
            _text(person.user_id, "user_id", required=True)
            if person.kind != "person" or person.user_id in accounts:
                raise HouseholdContextError("invalid", "household_context_account_link_invalid")
            accounts.add(person.user_id)
    for relation in profile.relationships:
        _text(relation.relationship_id, "relationship_id", required=True)
        _text(relation.subject_person_id, "subject_person_id", required=True)
        _text(relation.object_person_id, "object_person_id", required=True)
        _text(relation.label, "relationship_label", required=True)
        if (relation.relationship_id in relations
                or relation.subject_person_id == relation.object_person_id
                or not {relation.subject_person_id, relation.object_person_id} <= people):
            raise HouseholdContextError("invalid", "household_context_relationship_invalid")
        relations.add(relation.relationship_id)
    return _json(asdict(profile))


def _decode_profile(payload: str, active_users: set[str]) -> HouseholdProfile:
    try:
        value = json.loads(payload)
        profile = HouseholdProfile(
            interaction_defaults=value["interaction_defaults"],
            notes=tuple(HouseholdNote(**note) for note in value["notes"]),
            people=tuple(HouseholdPerson(**person) for person in value["people"]),
            relationships=tuple(HouseholdRelationship(**relation) for relation in value["relationships"]),
        )
        _profile_payload(profile)
    except (ValueError, KeyError, AttributeError, TypeError) as error:
        raise HouseholdContextError("unavailable", "household_context_profile_unavailable") from error
    return replace(profile, people=tuple(
        person if person.user_id is None or person.user_id in active_users else replace(person, user_id=None)
        for person in profile.people
    ))


def _preference_payload(preferences: MemberPreferences) -> str:
    if not isinstance(preferences, MemberPreferences):
        raise HouseholdContextError("invalid", "household_context_preferences_invalid")
    fields = asdict(preferences)
    for field, limit in PREFERENCE_MAX_BYTES.items():
        _text(fields[field], field, max_bytes=limit)
    return _json(fields)


class HouseholdContextStore:
    def __init__(
        self, users: V2UserStore, *, legacy_config_dir: str | Path | None = None,
        packaged_config_dir: str | Path | None = None,
    ):
        self._users = users
        self._legacy_dir = Path(legacy_config_dir or Path.home() / ".alphonse" / "agent-config").expanduser()
        self._packaged_dir = Path(packaged_config_dir or packaged_agent_config_dir()).expanduser()
        with self._transaction(write=True) as conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS v2_household_context (
                singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                revision INTEGER NOT NULL, payload TEXT NOT NULL, recovery_revision TEXT
            ) STRICT""")
            conn.execute("""CREATE TABLE IF NOT EXISTS v2_member_context_preferences (
                user_id TEXT PRIMARY KEY REFERENCES v2_users(user_id) ON DELETE CASCADE,
                revision INTEGER NOT NULL, payload TEXT NOT NULL, recovery_revision TEXT
            ) STRICT""")

    @contextmanager
    def _transaction(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        try:
            if self._users.is_ephemeral:
                with self._users._connect() as conn:
                    conn.execute("PRAGMA foreign_keys = ON")
                    conn.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                    yield conn
            else:
                with transaction(self._users.db_path, immediate=write) as conn:
                    yield conn
        except sqlite3.Error as error:
            raise HouseholdContextError("unavailable", "household_context_storage_unavailable") from error

    def read_household(self, *, actor_user_id: str) -> ContextRecord[HouseholdProfile]:
        with self._transaction() as conn:
            _require_actor(conn, actor_user_id)
            return _read_household(conn, active_only=True)

    def read_household_for_edit(self, *, actor_user_id: str) -> ContextRecord[HouseholdProfile]:
        """Preserve links to deactivated accounts in the admin editing view."""
        with self._transaction() as conn:
            _require_actor(conn, actor_user_id, admin=True)
            return _read_household(conn, active_only=False)

    def read_interaction_defaults(self, *, actor_user_id: str) -> ContextRecord[str]:
        """Read only the small shared field suitable for the routine context."""
        with self._transaction() as conn:
            return interaction_defaults_locked(conn, actor_user_id)

    def save_household(
        self, *, actor_user_id: str, profile: HouseholdProfile, expected_revision: int,
    ) -> ContextRecord[HouseholdProfile]:
        with self._transaction(write=True) as conn:
            _require_actor(conn, actor_user_id, admin=True)
            return self._save_household(conn, profile, expected_revision)

    def read_preferences(self, *, actor_user_id: str) -> ContextRecord[MemberPreferences]:
        with self._transaction() as conn:
            return preferences_locked(conn, actor_user_id)

    def save_preferences(
        self, *, actor_user_id: str, preferences: MemberPreferences, expected_revision: int,
        source_revision: str | None = None, authorize: Callable[[], None] | None = None,
    ) -> ContextRecord[MemberPreferences]:
        """Save structured choices. Supply the source revision when adopting a legacy preview."""
        with self._transaction(write=True) as conn:
            _require_actor(conn, actor_user_id)
            _required_revision(expected_revision)
            if source_revision is not None:
                _required_source_revision(source_revision)
            payload = _preference_payload(preferences)
            row = _preference_row(conn, actor_user_id)
            revision = row["revision"] if row else 0
            if _already_saved(row, payload, source_revision):
                return ContextRecord("saved", revision, preferences)
            if revision != expected_revision:
                raise HouseholdContextError("conflict", "household_context_revision_conflict")
            if source_revision is not None:
                preview = self._preview_preferences(conn, actor_user_id)
                _require_reviewed_sources(source_revision, preview)
            # Revalidate the grant after acquiring the write lock and any
            # recovery reads. The active actor row cannot change before commit.
            if authorize is not None:
                authorize()
            conn.execute("""INSERT INTO v2_member_context_preferences (user_id, revision, payload, recovery_revision)
                VALUES (?, ?, ?, ?) ON CONFLICT (user_id) DO UPDATE SET
                revision=excluded.revision, payload=excluded.payload, recovery_revision=excluded.recovery_revision""",
                (actor_user_id, revision + 1, payload, source_revision))
            return ContextRecord("saved", revision + 1, preferences)

    def preview_legacy_preferences(self, *, actor_user_id: str) -> PreferenceRecoveryPreview:
        """Expose original personal prose only to its current authenticated owner."""
        with self._transaction() as conn:
            _require_actor(conn, actor_user_id)
            return self._preview_preferences(conn, actor_user_id)

    def preview_recovery(self, *, actor_user_id: str) -> RecoveryPreview:
        with self._transaction() as conn:
            _require_actor(conn, actor_user_id, admin=True)
            return self._preview_recovery(conn)

    def apply_recovery(
        self, *, actor_user_id: str, profile: HouseholdProfile, expected_revision: int, source_revision: str,
    ) -> ContextRecord[HouseholdProfile]:
        """Persist the reviewed draft if both the profile and sources are current."""
        with self._transaction(write=True) as conn:
            _require_actor(conn, actor_user_id, admin=True)
            _required_source_revision(source_revision)
            return self._save_household(conn, profile, expected_revision, source_revision)

    def _save_household(
        self, conn: sqlite3.Connection, profile: HouseholdProfile,
        expected_revision: int, source_revision: str | None = None,
    ) -> ContextRecord[HouseholdProfile]:
        _required_revision(expected_revision)
        payload = _profile_payload(profile)
        row = _household_row(conn)
        active_users = _user_ids(conn, active_only=True)
        retained_links = set()
        if row:
            previous = _decode_profile(row["payload"], _user_ids(conn, active_only=False))
            retained_links = {(person.person_id, person.user_id) for person in previous.people}
        if any(person.user_id is not None and person.user_id not in active_users
               and (person.person_id, person.user_id) not in retained_links for person in profile.people):
            raise HouseholdContextError("invalid", "household_context_account_link_invalid")
        revision = row["revision"] if row else 0
        if _already_saved(row, payload, source_revision):
            return ContextRecord("saved", revision, profile)
        if revision != expected_revision:
            raise HouseholdContextError("conflict", "household_context_revision_conflict")
        if source_revision is not None:
            _require_reviewed_sources(source_revision, self._preview_recovery(conn))
        conn.execute("""INSERT INTO v2_household_context (singleton, revision, payload, recovery_revision)
            VALUES (1, ?, ?, ?) ON CONFLICT(singleton) DO UPDATE SET
            revision=excluded.revision, payload=excluded.payload, recovery_revision=excluded.recovery_revision""",
            (revision + 1, payload, source_revision))
        return ContextRecord("saved", revision + 1, profile)

    def _preview_recovery(self, conn: sqlite3.Connection) -> RecoveryPreview:
        row = _household_row(conn)
        workspace = _setting(conn, "workspace_root")
        current = Path(workspace) / "agent-config" if workspace else default_agent_config_dir().expanduser()
        packaged = {name: _read_source(self._packaged_dir, name)[1] for name in _LEGACY_FILES}
        return RecoveryPreview(
            row["revision"] if row else 0,
            *_sources(current, self._legacy_dir, _LEGACY_FILES, packaged),
        )

    def _preview_preferences(self, conn: sqlite3.Connection, actor: str) -> PreferenceRecoveryPreview:
        if actor in {".", ".."} or Path(actor).name != actor or "\\" in actor or "\x00" in actor:
            raise HouseholdContextError("unavailable", "household_context_preferences_source_unavailable")
        row = _preference_row(conn, actor)
        workspace = _setting(conn, "workspace_root")
        legacy_root = _setting(conn, "users_root")
        legacy = Path(legacy_root).expanduser() if legacy_root else Path.home() / ".alphonse" / "users"
        current = Path(workspace) / "users" if workspace else legacy
        return PreferenceRecoveryPreview(
            row["revision"] if row else 0,
            *_sources(current, legacy, (USER_CONTEXT_FILENAME,), {}, actor=actor),
        )


def interaction_defaults_locked(conn: sqlite3.Connection, actor_user_id: str) -> ContextRecord[str]:
    _require_actor(conn, actor_user_id)
    row = conn.execute("""SELECT revision, json_extract(payload, '$.interaction_defaults') AS defaults
        FROM v2_household_context WHERE singleton = 1""").fetchone()
    if row is None:
        return ContextRecord("missing", 0)
    try:
        _text(row["defaults"], "interaction_defaults", max_bytes=INTERACTION_DEFAULTS_MAX_BYTES)
    except HouseholdContextError as error:
        raise HouseholdContextError("unavailable", "household_context_defaults_unavailable") from error
    return ContextRecord("available", row["revision"], row["defaults"])


def preferences_locked(conn: sqlite3.Connection, actor_user_id: str) -> ContextRecord[MemberPreferences]:
    _require_actor(conn, actor_user_id)
    row = _preference_row(conn, actor_user_id)
    if row is None:
        return ContextRecord("missing", 0)
    try:
        preferences = MemberPreferences(**json.loads(row["payload"]))
        _preference_payload(preferences)
    except (ValueError, TypeError) as error:
        raise HouseholdContextError("unavailable", "household_context_preferences_unavailable") from error
    return ContextRecord("available", row["revision"], preferences)


def _require_actor(conn: sqlite3.Connection, actor: str, *, admin: bool = False) -> None:
    if not isinstance(actor, str) or not actor:
        raise HouseholdContextError("denied", "household_context_access_denied")
    row = conn.execute("SELECT role FROM v2_users WHERE user_id = ? AND is_active = 1", (actor,)).fetchone()
    if row is None or (admin and (row["role"] not in {"admin", "owner"} or _setting(conn, "admin_user_id") != actor)):
        raise HouseholdContextError("denied", "household_context_access_denied")


def _setting(conn: sqlite3.Connection, key: str) -> str:
    row = conn.execute("SELECT value FROM v2_user_settings WHERE key = ?", (key,)).fetchone()
    return row["value"] if row else ""


def _user_ids(conn: sqlite3.Connection, *, active_only: bool) -> set[str]:
    query = "SELECT user_id FROM v2_users WHERE is_active = 1" if active_only else "SELECT user_id FROM v2_users"
    return {row["user_id"] for row in conn.execute(query)}


def _read_household(conn: sqlite3.Connection, *, active_only: bool) -> ContextRecord[HouseholdProfile]:
    row = _household_row(conn)
    if row is None:
        return ContextRecord("missing", 0)
    return ContextRecord(
        "available", row["revision"], _decode_profile(row["payload"], _user_ids(conn, active_only=active_only)),
    )


def _already_saved(row: sqlite3.Row | None, payload: str, source_revision: str | None) -> bool:
    return bool(row and payload == row["payload"]
                and (source_revision is None or source_revision == row["recovery_revision"]))


def _require_reviewed_sources(revision: str, preview: RecoveryPreview | PreferenceRecoveryPreview) -> None:
    if revision != preview.source_revision:
        raise HouseholdContextError("conflict", "household_context_sources_changed")
    statuses = {source.status for source in preview.sources}
    if "populated" in statuses:
        return
    if "unavailable" in statuses:
        raise HouseholdContextError("unavailable", "household_context_recovery_unavailable")
    raise HouseholdContextError("invalid", "household_context_no_recovery_sources")


def _household_row(conn: sqlite3.Connection) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM v2_household_context WHERE singleton = 1").fetchone()


def _preference_row(conn: sqlite3.Connection, actor: str) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM v2_member_context_preferences WHERE user_id = ?", (actor,)).fetchone()


def _sources(
    current: Path, legacy: Path, names: tuple[str, ...], packaged: dict[str, str | None],
    *, actor: str | None = None,
) -> tuple[str, tuple[RecoverySource, ...], tuple[str, ...]]:
    roots = [("workspace", current)]
    if current.absolute() != legacy.absolute():
        roots.append(("legacy", legacy))
    sources = []
    identities = []
    populated: dict[str, set[str]] = {}
    for origin, root in roots:
        for name in names:
            status, content = _read_source(root, name, actor=actor)
            if content is not None and _is_stock(name, content, packaged.get(name)):
                status = "stock"
            digest = sha256(content.encode("utf-8")).hexdigest() if content is not None else None
            sources.append(RecoverySource(origin, name, status, content))
            identities.append((origin, str(root.absolute()), actor, name, status, digest))
            if status == "populated":
                populated.setdefault(name, set()).add(content)
    conflicts = tuple(name for name, values in populated.items() if len(values) > 1)
    return sha256(_json(identities).encode("utf-8")).hexdigest(), tuple(sources), conflicts


def _read_source(
    root: Path, name: str, *, actor: str | None = None,
) -> tuple[Literal["missing", "populated", "unavailable"], str | None]:
    if not hasattr(os, "O_NOFOLLOW") or not hasattr(os, "O_DIRECTORY") or os.open not in os.supports_dir_fd:
        return "unavailable", None
    try:
        with ExitStack() as resources:
            flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
            directory = os.open(root, flags)
            resources.callback(os.close, directory)
            if actor is not None:
                directory = os.open(actor, flags, dir_fd=directory)
                resources.callback(os.close, directory)
            descriptor = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
            with os.fdopen(descriptor, "rb") as file:
                if not stat.S_ISREG(os.fstat(file.fileno()).st_mode):
                    return "unavailable", None
                return "populated", file.read().decode("utf-8")
    except FileNotFoundError:
        return "missing", None
    except (OSError, UnicodeDecodeError):
        return "unavailable", None


def _is_stock(name: str, content: str, packaged: str | None) -> bool:
    normalized = content.replace("\r\n", "\n").strip()
    return normalized in {"", _EMPTY_HEADINGS[name]} or (
        packaged is not None and normalized == packaged.replace("\r\n", "\n").strip()
    )
