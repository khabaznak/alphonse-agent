"""The Desktop settings endpoint binds settings operations to its authenticated peer."""

from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest

from alphonse.agent_v2 import household_context_settings
from alphonse.agent_v2.household_context import HouseholdContextStore
from alphonse.agent_v2.ipc import PROTOCOL_VERSION, V2DaemonClient, V2DaemonServer
from alphonse.agent_v2.users import V2UserStore


def test_desktop_context_persists_and_never_infers_conversation_use(tmp_path, monkeypatch):
    users = V2UserStore(tmp_path / "state.sqlite")
    owner = users.onboard(display_name="Synthetic owner", users_root=tmp_path / "users")
    member = users.create_user(display_name="Synthetic member", user_id="member")
    workspace = tmp_path / "workspace"
    users.set_workspace_root(workspace)
    monkeypatch.setattr(household_context_settings, "HouseholdContextStore",
                        lambda store: HouseholdContextStore(store, legacy_config_dir=tmp_path / "legacy"))
    active_profile = workspace / "agent-config" / "GlobalContext.md"
    active_profile.parent.mkdir(parents=True)
    active_profile.write_text("Earlier shared context.\n", encoding="utf-8")
    private_file = users.profile_path(owner.user_id)
    private_file.write_text("Earlier private preference.\n", encoding="utf-8")
    users.profile_path(member.user_id).write_text("Other member sentinel.\n", encoding="utf-8")

    daemon = SimpleNamespace(runtime=SimpleNamespace(user_store=users), experimental_owner_only=True)
    # Keep the temporary socket path short on macOS.
    with TemporaryDirectory(prefix="alph-context-", dir="/tmp") as socket_dir:
        server = V2DaemonServer(daemon, f"{socket_dir}/test.sock", experimental_owner_ingress=True)
        server.start()
        client = V2DaemonClient(server.socket_path)

        def request(action, **params):
            params.setdefault("user", owner.user_id)
            return client.request("desktop_household_context", action=action, **params)

        try:
            assert request("read_profile") == {"status": "missing", "revision": 0, "value": None}
            preview = request("preview_recovery")
            assert any(source["content"] == "Earlier shared context.\n" for source in preview["sources"])
            profile = {"interaction_defaults": "Prefer concise replies", "notes": [
                {"title": "Earlier household context", "content": "Earlier shared context.\n"},
            ], "people": [
                {"person_id": "person-owner", "name": "Synthetic owner", "kind": "person", "user_id": owner.user_id},
                {"person_id": "person-member", "name": "Synthetic member", "kind": "person", "user_id": member.user_id},
            ], "relationships": [{
                "relationship_id": "relationship-one", "subject_person_id": "person-owner",
                "label": "sibling", "object_person_id": "person-member",
            }]}
            response = request("save_profile", profile=profile, expected_revision=0,
                               source_revision=preview["source_revision"])
            revision = response["revision"]
            assert response == {"status": "saved", "revision": revision, "value": profile}
            assert request("read_profile") == {**response, "status": "available"}
            assert request("availability", revision=revision) == {"status": "unverified"}
            assert request("availability", revision=revision + 1) == {"status": "unavailable"}
            with pytest.raises(RuntimeError, match="household_context_revision_conflict"):
                request("save_profile", profile={**profile, "interaction_defaults": "Stale"}, expected_revision=0)
            assert active_profile.read_text(encoding="utf-8") == "Earlier shared context.\n"
            assert request("read_profile")["value"] == profile

            own_preview = request("preview_preferences")
            assert "Earlier private preference" in str(own_preview)
            assert "Other member sentinel" not in str(own_preview)
            preferences = {"address_name": "Mara", "language": "es", "communication": "", "accessibility": ""}
            saved = request("save_preferences", preferences=preferences, expected_revision=0,
                            source_revision=own_preview["source_revision"])
            assert request("read_preferences") == {**saved, "status": "available"}
            assert private_file.read_text(encoding="utf-8") == "Earlier private preference.\n"

            for action in ("read_profile", "preview_recovery", "read_preferences", "preview_preferences"):
                with pytest.raises(RuntimeError, match="household_context_access_denied"):
                    request(action, user=member.user_id)
            with pytest.raises(RuntimeError, match="household_context_payload_invalid"):
                request("read_preferences", actor_user_id=owner.user_id)
            with pytest.raises(RuntimeError, match="household_context_payload_invalid"):
                request("read_profile", profile=profile)
            users.update_user(owner.user_id, is_active=False)
            with pytest.raises(RuntimeError, match="household_context_access_denied"):
                request("read_preferences")
        finally:
            server.stop()


def test_desktop_context_rejects_a_peer_failure_before_resolving_identity(monkeypatch):
    daemon = SimpleNamespace(experimental_owner_only=True)
    server = V2DaemonServer(daemon, experimental_owner_ingress=True)
    monkeypatch.setattr(server, "_accepting_handlers", True)

    def denied(_connection):
        raise PermissionError("management_peer_denied")

    monkeypatch.setattr(server, "_local_peer_uid", denied)
    with pytest.raises(PermissionError, match="management_peer_denied"):
        server._desktop_household_context(object(), {"version": PROTOCOL_VERSION, "params": {}})
