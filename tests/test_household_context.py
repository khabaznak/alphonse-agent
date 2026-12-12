from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier

import pytest

from alphonse.agent_v2.agent_config import GLOBAL_CONTEXT_FILE, PHILOSOPHY_FILE
from alphonse.agent_v2.core.io.identity import V2IdentityResolver
from alphonse.agent_v2.database import transaction
from alphonse.agent_v2.household_context import (
    INTERACTION_DEFAULTS_MAX_BYTES,
    PREFERENCE_MAX_BYTES,
    HouseholdContextError,
    HouseholdContextStore,
    HouseholdNote,
    HouseholdPerson,
    HouseholdProfile,
    HouseholdRelationship,
    MemberPreferences,
)
from alphonse.agent_v2.users import USER_CONTEXT_FILENAME, V2UserStore


@pytest.fixture()
def stores(tmp_path):
    users = V2UserStore(tmp_path / "test-users.sqlite")
    users.set_workspace_root(tmp_path / "Workspace")
    users.set_users_root(tmp_path / "legacy-users")
    owner = users.onboard(display_name="Sample owner")
    member = users.create_user(display_name="Sample member")
    current = users.agent_config_root()
    legacy = tmp_path / "legacy" / "agent-config"
    packaged = tmp_path / "packaged"
    for directory in (current, legacy, packaged):
        directory.mkdir(parents=True)
    context = HouseholdContextStore(users, legacy_config_dir=legacy, packaged_config_dir=packaged)
    return users, owner, member, context, current, legacy, packaged


def assert_context_error(status, code, function, **kwargs):
    with pytest.raises(HouseholdContextError) as caught:
        function(**kwargs)
    assert (caught.value.status, caught.value.code) == (status, code)


def test_shared_people_and_private_preferences_survive_restart_and_workspace_move(stores, tmp_path):
    users, owner, member, context, _, legacy, packaged = stores
    owner_id = owner.user_id
    member_id = member.user_id
    profile = HouseholdProfile(
        interaction_defaults="Offer a brief summary first.",
        notes=(HouseholdNote("Routines", "Longer shared notes. " * 500),),
        people=(
            HouseholdPerson("p1", "The owner", user_id=owner_id),
            HouseholdPerson("p2", "The member", user_id=member_id),
            HouseholdPerson("p3", "A family friend"),
            HouseholdPerson("p4", "The dog", kind="pet"),
        ),
        relationships=(
            HouseholdRelationship("rel-1", "p1", "daughter", "p2"),
            HouseholdRelationship("rel-2", "p1", "dog", "p4"),
        ),
    )
    assert context.read_household(actor_user_id=member_id).status == "missing"
    assert context.read_interaction_defaults(actor_user_id=member_id).status == "missing"
    assert context.read_preferences(actor_user_id=member_id).status == "missing"
    saved = context.save_household(actor_user_id=owner_id, profile=profile, expected_revision=0)
    assert (saved.status, saved.revision) == ("saved", 1)
    defaults = context.read_interaction_defaults(actor_user_id=member_id)
    assert (defaults.status, defaults.value, defaults.revision) == ("available", profile.interaction_defaults, 1)
    private = MemberPreferences(address_name="Preferred name", language="es", communication="Use usted.")
    assert context.save_preferences(actor_user_id=member_id, preferences=private, expected_revision=0).status == "saved"
    assert context.read_preferences(actor_user_id=owner_id).status == "missing"

    # The canonical DB and structured identities remain stable while the
    # filesystem-backed member directory moves to a different Workspace.
    original_user_source = users.profile_path(member_id)
    original_user_source.write_text("Existing personal prose must remain available.", encoding="utf-8")
    users.set_workspace_root(tmp_path / "Other Workspace")
    restarted = HouseholdContextStore(V2UserStore(users.db_path), legacy_config_dir=legacy, packaged_config_dir=packaged)
    assert restarted.read_household(actor_user_id=member_id).value == profile
    assert restarted.read_preferences(actor_user_id=member_id).value == private
    assert users.profile_path(member_id).read_bytes() == original_user_source.read_bytes()

    users.update_user(member_id, is_active=False)
    assert_context_error("denied", "household_context_access_denied", restarted.read_household, actor_user_id=member_id)
    assert_context_error("denied", "household_context_access_denied", restarted.read_preferences, actor_user_id=member_id)
    home = restarted.read_household(actor_user_id=owner_id).value
    assert home.people[1] == replace(profile.people[1], user_id=None)
    assert home.relationships == profile.relationships


def test_untrusted_or_wrong_role_cannot_edit_shared_or_read_recovery(stores):
    users, owner, member, context, *_ = stores
    profile = HouseholdProfile(interaction_defaults="Shared rules")
    for actor in (member.user_id, "", "unknown"):
        assert_context_error("denied", "household_context_access_denied", context.save_household,
                             actor_user_id=actor, profile=profile, expected_revision=0)
        assert_context_error("denied", "household_context_access_denied", context.preview_recovery,
                             actor_user_id=actor)
    users.update_user(owner.user_id, is_active=False)
    assert_context_error("denied", "household_context_access_denied", context.save_preferences,
                         actor_user_id=owner.user_id, preferences=MemberPreferences(), expected_revision=0)


def test_recovery_classifies_both_copies_and_requires_explicit_review(stores):
    _, owner, _, context, current, legacy, packaged = stores
    stock = "# Global Context\n\nPackaged guidance.\n"
    old = "# Global Context\r\n\r\nOriginal household prose and longer notes.\r\n"
    old_philosophy = "# Philosophy\n\nOur old household style.\n"
    (packaged / GLOBAL_CONTEXT_FILE).write_text(stock, encoding="utf-8")
    (current / GLOBAL_CONTEXT_FILE).write_text(stock, encoding="utf-8")
    (legacy / GLOBAL_CONTEXT_FILE).write_bytes(old.encode("utf-8"))
    (legacy / PHILOSOPHY_FILE).write_text(old_philosophy, encoding="utf-8")
    (legacy / "CoreContext.md").write_text("# Core Context\n\nThe original role.", encoding="utf-8")
    originals = {path: path.read_bytes() for root in (legacy, current) for path in root.iterdir()}

    review = context.preview_recovery(actor_user_id=owner.user_id)
    sources = {(entry.origin, entry.name): entry for entry in review.sources}
    assert sources["workspace", GLOBAL_CONTEXT_FILE].status == "stock"
    assert (sources["legacy", GLOBAL_CONTEXT_FILE].status, sources["legacy", GLOBAL_CONTEXT_FILE].content) == (
        "populated", old,
    )
    assert sources["workspace", PHILOSOPHY_FILE].status == "missing"
    assert sources["legacy", PHILOSOPHY_FILE].status == "populated"
    assert sources["legacy", "CoreContext.md"].status == "populated"
    assert review.conflicts == ()
    assert context.read_household(actor_user_id=owner.user_id).status == "missing"

    draft = HouseholdProfile(interaction_defaults="Reviewed shared guidance", notes=(HouseholdNote("Legacy note", old),))
    receipt = context.apply_recovery(actor_user_id=owner.user_id, profile=draft,
                                     expected_revision=review.household_revision, source_revision=review.source_revision)
    assert (receipt.status, receipt.revision, receipt.value) == ("saved", 1, draft)
    # A network retry of the exact committed request acknowledges that revision.
    assert context.apply_recovery(actor_user_id=owner.user_id, profile=draft,
                                  expected_revision=0, source_revision=review.source_revision) == receipt
    assert all(path.read_bytes() == content for path, content in originals.items())


def test_recovery_detects_conflict_and_rechecks_source_and_saved_revision(stores):
    _, owner, _, context, current, legacy, _ = stores
    current_file = current / GLOBAL_CONTEXT_FILE
    legacy_file = legacy / GLOBAL_CONTEXT_FILE
    current_file.write_text("Edited Workspace guidance", encoding="utf-8")
    legacy_file.write_text("Different legacy guidance", encoding="utf-8")
    review = context.preview_recovery(actor_user_id=owner.user_id)
    assert review.conflicts == (GLOBAL_CONTEXT_FILE,)

    legacy_file.write_text("Legacy guidance changed during review", encoding="utf-8")
    draft = HouseholdProfile(interaction_defaults="Approved shared settings")
    assert_context_error("conflict", "household_context_sources_changed", context.apply_recovery,
                         actor_user_id=owner.user_id, profile=draft,
                         expected_revision=0, source_revision=review.source_revision)
    assert context.read_household(actor_user_id=owner.user_id).status == "missing"

    review = context.preview_recovery(actor_user_id=owner.user_id)
    newer = HouseholdProfile(interaction_defaults="Separately saved settings")
    context.save_household(actor_user_id=owner.user_id, profile=newer, expected_revision=0)
    assert_context_error("conflict", "household_context_revision_conflict", context.apply_recovery,
                         actor_user_id=owner.user_id, profile=draft,
                         expected_revision=0, source_revision=review.source_revision)
    fresh_review = context.preview_recovery(actor_user_id=owner.user_id)
    assert fresh_review.household_revision == 1
    assert context.apply_recovery(actor_user_id=owner.user_id, profile=draft, expected_revision=1,
                                  source_revision=fresh_review.source_revision).revision == 2
    assert current_file.read_text(encoding="utf-8") == "Edited Workspace guidance"
    assert legacy_file.read_text(encoding="utf-8") == "Legacy guidance changed during review"


def test_failed_database_commit_keeps_profile_and_full_original_for_retry(stores):
    users, owner, _, context, current, legacy, _ = stores
    source = legacy / GLOBAL_CONTEXT_FILE
    original = "Original w\u00edth a longer explanation.\r\n".encode("utf-8")
    source.write_bytes(original)
    draft = HouseholdProfile(interaction_defaults="Reviewed notes")
    saved = context.save_household(actor_user_id=owner.user_id,
                                  profile=HouseholdProfile(interaction_defaults="Current notes"), expected_revision=0)
    review = context.preview_recovery(actor_user_id=owner.user_id)
    with transaction(users.db_path, immediate=True) as conn:
        conn.execute("""CREATE TRIGGER synthetic_failed_update AFTER UPDATE ON v2_household_context
            BEGIN SELECT RAISE(ABORT, 'simulated write failure'); END""")
    assert_context_error("unavailable", "household_context_storage_unavailable", context.apply_recovery,
                         actor_user_id=owner.user_id, profile=draft,
                         expected_revision=saved.revision, source_revision=review.source_revision)
    assert context.read_household(actor_user_id=owner.user_id).value == saved.value
    assert source.read_bytes() == original
    assert list(current.iterdir()) == []
    with transaction(users.db_path, immediate=True) as conn:
        conn.execute("DROP TRIGGER synthetic_failed_update")
    assert context.apply_recovery(actor_user_id=owner.user_id, profile=draft, expected_revision=saved.revision,
                                  source_revision=review.source_revision).revision == 2


def test_unavailable_source_does_not_read_a_symlink_target_or_overwrite_anything(stores, tmp_path):
    _, owner, _, context, _, legacy, _ = stores
    foreign = tmp_path / "elsewhere.md"
    foreign.write_text("Unrelated contents", encoding="utf-8")
    (legacy / GLOBAL_CONTEXT_FILE).symlink_to(foreign)
    review = context.preview_recovery(actor_user_id=owner.user_id)
    source = next(entry for entry in review.sources if entry.origin == "legacy" and entry.name == GLOBAL_CONTEXT_FILE)
    assert (source.status, source.content) == ("unavailable", None)
    assert_context_error("unavailable", "household_context_recovery_unavailable", context.apply_recovery,
                         actor_user_id=owner.user_id, profile=HouseholdProfile(),
                         expected_revision=0, source_revision=review.source_revision)
    assert context.read_household(actor_user_id=owner.user_id).status == "missing"


def test_reviewed_partial_recovery_saves_only_after_reviewing_the_unavailable_state(stores, tmp_path):
    _, owner, _, context, current, legacy, _ = stores
    current_file = current / GLOBAL_CONTEXT_FILE
    current_file.write_bytes(b"Usable household notes.\r\n")
    legacy_file = legacy / PHILOSOPHY_FILE
    legacy_file.write_bytes(b"Separate legacy guidance.\r\n")
    first = context.preview_recovery(actor_user_id=owner.user_id)
    assert all(source.status != "unavailable" for source in first.sources)

    original_legacy = tmp_path / "original-legacy.md"
    legacy_file.rename(original_legacy)
    legacy_file.symlink_to(original_legacy)
    draft = HouseholdProfile(notes=(HouseholdNote("Reviewed note", "Usable household notes."),))

    assert_context_error("conflict", "household_context_sources_changed", context.apply_recovery,
                         actor_user_id=owner.user_id, profile=draft,
                         expected_revision=0, source_revision=first.source_revision)
    assert context.read_household(actor_user_id=owner.user_id).status == "missing"

    reviewed = context.preview_recovery(actor_user_id=owner.user_id)
    statuses = {(source.origin, source.name): source.status for source in reviewed.sources}
    assert statuses["workspace", GLOBAL_CONTEXT_FILE] == "populated"
    assert statuses["legacy", PHILOSOPHY_FILE] == "unavailable"
    saved = context.apply_recovery(actor_user_id=owner.user_id, profile=draft,
                                   expected_revision=0, source_revision=reviewed.source_revision)
    assert (saved.status, saved.revision, saved.value) == ("saved", 1, draft)
    assert context.read_household(actor_user_id=owner.user_id).value == draft
    assert current_file.read_bytes() == b"Usable household notes.\r\n"
    assert legacy_file.is_symlink()
    assert original_legacy.read_bytes() == b"Separate legacy guidance.\r\n"


def test_short_fields_validate_utf8_bytes_and_reject_invalid_relationships(stores):
    _, owner, member, context, *_ = stores
    short = "é" * (INTERACTION_DEFAULTS_MAX_BYTES // 2)
    context.save_household(actor_user_id=owner.user_id, profile=HouseholdProfile(interaction_defaults=short),
                           expected_revision=0)
    assert_context_error("invalid", "household_context_interaction_defaults_too_long", context.save_household,
                         actor_user_id=owner.user_id, profile=HouseholdProfile(interaction_defaults=short + "x"),
                         expected_revision=1)
    assert_context_error("invalid", "household_context_communication_too_long", context.save_preferences,
                         actor_user_id=member.user_id,
                         preferences=MemberPreferences(communication="x" * (PREFERENCE_MAX_BYTES["communication"] + 1)),
                         expected_revision=0)
    assert_context_error("invalid", "household_context_relationship_invalid", context.save_household,
                         actor_user_id=owner.user_id, expected_revision=1,
                         profile=HouseholdProfile(people=(HouseholdPerson("p1", "A person"),), relationships=(
                             HouseholdRelationship("rel-1", "p1", "friend", "missing"),
                         )))
    assert_context_error("invalid", "household_context_account_link_invalid", context.save_household,
                         actor_user_id=owner.user_id, expected_revision=1,
                         profile=HouseholdProfile(people=(HouseholdPerson("p1", "A pet", "pet", member.user_id),)))
    assert context.read_household(actor_user_id=owner.user_id).revision == 1


def test_simultaneous_edits_from_same_version_have_one_winner(stores):
    _, owner, _, context, *_ = stores
    start = Barrier(2)

    def edit(value):
        start.wait(timeout=5)
        try:
            return context.save_household(actor_user_id=owner.user_id, expected_revision=0,
                                          profile=HouseholdProfile(interaction_defaults=value))
        except HouseholdContextError as error:
            return error

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(edit, ("First draft", "Second draft")))
    assert sorted(result.status for result in outcomes) == ["conflict", "saved"]
    receipt = next(result for result in outcomes if result.status == "saved")
    latest = context.read_household(actor_user_id=owner.user_id)
    assert (latest.revision, latest.value) == (receipt.revision, receipt.value)


def test_preferences_require_fresh_revision_and_clear_when_account_removed(stores):
    users, owner, member, context, *_ = stores
    first = MemberPreferences(communication="Private")
    second = MemberPreferences(communication="Revised")
    saved = context.save_preferences(actor_user_id=member.user_id, preferences=first, expected_revision=0)
    assert context.save_preferences(actor_user_id=member.user_id, preferences=first, expected_revision=0) == saved
    assert_context_error("conflict", "household_context_revision_conflict", context.save_preferences,
                         actor_user_id=member.user_id, preferences=second, expected_revision=0)
    assert context.save_preferences(actor_user_id=member.user_id, preferences=second, expected_revision=1).revision == 2
    users.delete_user(member.user_id)
    assert context.read_preferences(actor_user_id=owner.user_id).status == "missing"
    with transaction(users.db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM v2_member_context_preferences").fetchone()[0] == 0


def test_admin_edit_preserves_inactive_links_without_enabling_contact(stores):
    users, owner, member, context, *_ = stores
    profile = HouseholdProfile(people=(HouseholdPerson("p1", "Someone", user_id=member.user_id),))
    users.bind_address(user_id=member.user_id, integration_id="test-chat", provider_key="test",
                       provider_user_id="fictional-address")
    resolver = V2IdentityResolver(user_store=users)
    assert resolver.resolve_outbound_address(alphonse_user_id=member.user_id).resolved
    assert_context_error("denied", "household_context_access_denied", context.read_household_for_edit,
                         actor_user_id=member.user_id)
    context.save_household(actor_user_id=owner.user_id, profile=profile, expected_revision=0)
    users.update_user(member.user_id, is_active=False)
    assert context.read_household(actor_user_id=owner.user_id).value.people[0].user_id is None

    editing = context.read_household_for_edit(actor_user_id=owner.user_id)
    assert editing.value.people[0].user_id == member.user_id
    updated = replace(editing.value, interaction_defaults="A separate household change")
    context.save_household(actor_user_id=owner.user_id, profile=updated, expected_revision=editing.revision)
    assert context.read_household_for_edit(actor_user_id=owner.user_id).value == updated
    assert context.read_household(actor_user_id=owner.user_id).value.people[0].user_id is None
    contact = resolver.resolve_outbound_address(alphonse_user_id=member.user_id)
    assert not contact.resolved and contact.reason == "user_not_active"

    reassigned = replace(updated, people=(HouseholdPerson("p2", "Someone else", user_id=member.user_id),))
    assert_context_error("invalid", "household_context_account_link_invalid", context.save_household,
                         actor_user_id=owner.user_id, profile=reassigned, expected_revision=2)
    users.update_user(member.user_id, is_active=True)
    assert context.read_household(actor_user_id=owner.user_id).value == updated


def test_member_legacy_recovery_stays_private_preserves_full_prose_and_checks_sources(stores, tmp_path):
    users, owner, member, context, *_ = stores
    legacy = tmp_path / "legacy-users" / member.user_id
    legacy.mkdir()
    original = ("Earlier preference guidance.\r\n" * 900).encode("utf-8")
    legacy_profile = legacy / USER_CONTEXT_FILENAME
    legacy_profile.write_bytes(original)
    owner_profile = users.profile_path(owner.user_id)
    owner_profile.write_text("Private owner guidance.", encoding="utf-8")

    owner_preview = context.preview_legacy_preferences(actor_user_id=owner.user_id)
    assert all(source.content != original.decode("utf-8") for source in owner_preview.sources)
    preview = context.preview_legacy_preferences(actor_user_id=member.user_id)
    assert preview.preference_revision == 0
    assert [(source.origin, source.status) for source in preview.sources] == [
        ("workspace", "stock"), ("legacy", "populated"),
    ]
    assert preview.sources[1].content.encode("utf-8") == original

    draft = MemberPreferences(communication="Short reviewed guidance.")
    assert_context_error("conflict", "household_context_sources_changed", context.save_preferences,
                         actor_user_id=member.user_id, preferences=draft, expected_revision=0,
                         source_revision=owner_preview.source_revision)
    users.profile_path(member.user_id).write_text("New preference guidance.", encoding="utf-8")
    assert_context_error("conflict", "household_context_sources_changed", context.save_preferences,
                         actor_user_id=member.user_id, preferences=draft, expected_revision=0,
                         source_revision=preview.source_revision)
    fresh = context.preview_legacy_preferences(actor_user_id=member.user_id)
    assert fresh.conflicts == (USER_CONTEXT_FILENAME,)
    saved = context.save_preferences(actor_user_id=member.user_id, preferences=draft,
                                     expected_revision=fresh.preference_revision, source_revision=fresh.source_revision)
    assert context.save_preferences(actor_user_id=member.user_id, preferences=draft,
                                    expected_revision=0, source_revision=fresh.source_revision) == saved
    assert context.read_preferences(actor_user_id=owner.user_id).status == "missing"
    assert legacy_profile.read_bytes() == original
    assert owner_profile.read_text(encoding="utf-8") == "Private owner guidance."
