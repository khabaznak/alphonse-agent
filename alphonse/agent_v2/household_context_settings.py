"""Trusted Desktop settings adapter for household context and own preferences."""

from dataclasses import asdict

from alphonse.agent_v2.household_context import (
    HouseholdContextError,
    HouseholdContextStore,
    HouseholdNote,
    HouseholdPerson,
    HouseholdProfile,
    HouseholdRelationship,
    MemberPreferences,
)

_FIELDS = {
    "read_profile": set(),
    "save_profile": {"profile", "expected_revision"},
    "preview_recovery": set(),
    "availability": {"revision"},
    "read_preferences": set(),
    "save_preferences": {"preferences", "expected_revision"},
    "preview_preferences": set(),
}


def _profile(value):
    if not isinstance(value, dict) or set(value) != {"interaction_defaults", "notes", "people", "relationships"}:
        raise ValueError("household_context_profile_invalid")
    if any(not isinstance(value[key], list) for key in ("notes", "people", "relationships")):
        raise ValueError("household_context_profile_invalid")
    try:
        return HouseholdProfile(
            interaction_defaults=value["interaction_defaults"],
            notes=tuple(HouseholdNote(**item) for item in value["notes"]),
            people=tuple(HouseholdPerson(**item) for item in value["people"]),
            relationships=tuple(HouseholdRelationship(**item) for item in value["relationships"]),
        )
    except TypeError:
        raise ValueError("household_context_profile_invalid") from None


def _preferences(value):
    if not isinstance(value, dict) or set(value) != {"address_name", "language", "communication", "accessibility"}:
        raise ValueError("household_context_preferences_invalid")
    return MemberPreferences(**value)


def desktop_household_context(users, params):
    """Accept a request only after the IPC server has authenticated the local owner peer.

    The user field guards against stale UI identity. It cannot select an account.
    The designated Desktop actor's roster role governs household administration.
    """
    return _context_for_actor(users, params, users.admin_user(), allow_household=True)


def member_preferences(users, params, actor, authorize):
    """Caller holds the member session fence and supplies its authenticated user."""
    return _context_for_actor(users, params, actor, allow_household=False, authorize=authorize)


def _context_for_actor(users, params, actor_record, *, allow_household, authorize=None):
    if not isinstance(params, dict) or not isinstance(action := params.get("action"), str) or action not in _FIELDS:
        raise ValueError("household_context_payload_invalid")
    required = {"action", "user"} | _FIELDS[action]
    optional = {"source_revision"} if action in {"save_profile", "save_preferences"} else set()
    if not required <= params.keys() <= required | optional:
        raise ValueError("household_context_payload_invalid")
    if "source_revision" in params and not isinstance(params["source_revision"], str):
        raise ValueError("household_context_source_revision_invalid")

    if actor_record is None or not actor_record.is_active or params["user"] != actor_record.user_id:
        raise PermissionError("household_context_access_denied")
    actor = actor_record.user_id
    store = HouseholdContextStore(users)

    if action == "read_preferences":
        return asdict(store.read_preferences(actor_user_id=actor))
    if action == "preview_preferences":
        return asdict(store.preview_legacy_preferences(actor_user_id=actor))
    if action == "save_preferences":
        return asdict(store.save_preferences(
            actor_user_id=actor, preferences=_preferences(params["preferences"]), authorize=authorize,
            expected_revision=params["expected_revision"], source_revision=params.get("source_revision"),
        ))

    if not allow_household or actor_record.role not in {"admin", "owner"}:
        raise PermissionError("household_context_access_denied")
    if action == "read_profile":
        return asdict(store.read_household_for_edit(actor_user_id=actor))
    if action == "preview_recovery":
        return asdict(store.preview_recovery(actor_user_id=actor))
    if action == "save_profile":
        values = {"actor_user_id": actor, "profile": _profile(params["profile"]),
                  "expected_revision": params["expected_revision"]}
        if "source_revision" in params:
            return asdict(store.apply_recovery(**values, source_revision=params["source_revision"]))
        return asdict(store.save_household(**values))

    revision = params["revision"]
    if type(revision) is not int or revision <= 0:
        raise HouseholdContextError("invalid", "household_context_revision_invalid")
    from alphonse.agent_v2.core.intelligence.simple_loop.owner_atomic_checkpoint import (
        OwnerAtomicCheckpoint, _finalized_owner_reply,
    )
    from alphonse.agent_v2.core.intelligence.simple_loop.owner_household_context import defaults_locked

    # Only a finalized, acknowledged Desktop exchange with the exact
    # projected Settings receipt can establish availability in conversation.
    with store._transaction() as conn:
        view = defaults_locked(conn, actor)
        if view["household_revision"] != revision:
            return {"status": "unavailable"}
        if conn.execute("SELECT 1 FROM sqlite_master WHERE name='v2_task_checkpoints'").fetchone():
            receipt = OwnerAtomicCheckpoint._defaults_receipt(view)
            rows = conn.execute("""
                SELECT task_id FROM v2_task_checkpoints WHERE owner_id=? AND json_valid(task_state_json)
                AND json_extract(task_state_json, '$.metadata.owner_read_selected_draft.household_view.sha256')=?
                AND json_extract(task_state_json, '$.metadata.owner_read_desktop_pickup_started.status')='client_acknowledged'
                ORDER BY rowid DESC""", (actor, receipt["sha256"]))
            for row in rows:
                try:
                    reply = _finalized_owner_reply(conn, row["task_id"], owner=actor, include_selected=True)
                    if reply and reply[2].get("household_view") == receipt:
                        return {"status": "verified"}
                except (KeyError, TypeError, ValueError, AttributeError):
                    continue
    return {"status": "unverified"}
