"""Exercise the supported IPC operations used by Settings with disposable storage."""
from pathlib import Path

import pytest

from alphonse.agent_v2.artifacts import SQLiteArtifactStore
from alphonse.agent_v2.core.core import ToolExecutionContext
from alphonse.agent_v2.core.intelligence.simple_loop.owner_named_skill import read_reviewed_skill
from alphonse.agent_v2.core.intelligence.task_state import TaskState
from alphonse.agent_v2.core.messages import InMemoryMessageQueue
from alphonse.agent_v2.core.scheduled_tasks import ScheduledTaskStore
from alphonse.agent_v2.daemon import V2Daemon
from alphonse.agent_v2.runtime import build_runtime_host
from alphonse.agent_v2.skills import SkillStore
from alphonse.agent_v2.users import V2UserStore


@pytest.fixture
def workspace(tmp_path):
    users = V2UserStore(":memory:")
    admin = users.onboard(display_name="Fixture administrator", users_root=tmp_path / "workspace" / "users")
    users.set_workspace_root(tmp_path / "workspace")
    member = users.create_user(display_name="Fixture member")
    runtime = build_runtime_host(
        user=admin.user_id, user_store=users,
        skill_store=SkillStore(tmp_path / "workspace" / "skills"),
        artifact_store=SQLiteArtifactStore(":memory:"),
        schedule_store=ScheduledTaskStore(":memory:"),
    )
    daemon = V2Daemon(runtime)

    def request(method, **params):
        return daemon.ipc._dispatch({"method": method, "params": {"actor_user_id": admin.user_id, **params}})

    return request, runtime, member.user_id


def test_settings_skill_package_lifecycle_and_member_denial(workspace, tmp_path):
    request, runtime, member = workspace
    source = tmp_path / "disposable"
    source.mkdir()
    definition = "---\nname: disposable\ndescription: Disposable fixture\n---\n\n# Workflow\nRead a fixture.\n"
    (source / "SKILL.md").write_text(definition)
    skill_id = request("install_skill", source_directory=str(source))["skill"]["id"]
    assert any(s["id"] == skill_id for s in request("skills")["skills"])
    request("update_skill", skill_id=skill_id, description="Updated fixture")
    request("write_skill_file", skill_id=skill_id, path="notes.txt", content="A local note")
    assert request("read_skill_file", skill_id=skill_id, path="notes.txt")["content"] == "A local note"
    imported = tmp_path / "reference.txt"
    imported.write_text("Disposable reference")
    added = request("add_skill_file", skill_id=skill_id, source_path=str(imported))["path"]
    assert request("read_skill_file", skill_id=skill_id, path=added)["content"] == "Disposable reference"
    request("delete_skill_file", skill_id=skill_id, path="notes.txt")
    with pytest.raises(PermissionError, match="admin_required"):
        request("skills", actor_user_id=member)
    for method, params in [
        ("install_skill", {"source_directory": str(source)}),
        ("replace_skill", {"skill_id": skill_id, "source_directory": str(source)}),
        ("write_skill_file", {"skill_id": skill_id, "path": "notes.txt", "content": "denied"}),
        ("delete_skill", {"skill_id": skill_id}),
    ]:
        with pytest.raises(PermissionError, match="admin_required"):
            request(method, actor_user_id=member, **params)
    (source / "SKILL.md").write_text(definition.replace("Read a fixture.", "Read the updated fixture."))
    with pytest.raises(ValueError, match="skill_update_conflict"):
        request("replace_skill", skill_id=skill_id, source_directory=str(source))
    request("replace_skill", skill_id=skill_id, source_directory=str(source), resolution="accept-upstream")
    assert "updated fixture" in request("read_skill_file", skill_id=skill_id, path="SKILL.md")["content"]
    request("delete_skill", skill_id=skill_id)
    assert all(s["id"] != skill_id for s in request("skills")["skills"])


def test_administrator_revises_and_restores_a_portable_draft(workspace, tmp_path):
    """Exercise the Skill Authoring handoff independently of model quality."""
    request, runtime, member = workspace
    store = runtime.skill_store
    name = "pet-sitter-handoff"
    skill_id = f"skill:{name}"
    definition = (
        "---\nname: pet-sitter-handoff\ndescription: Prepare pet care instructions.\n---\n"
        "List feeding times. Flag any missing emergency contact for the owner.\n"
    )
    source = tmp_path / "drafts" / name
    source.mkdir(parents=True)
    (source / "SKILL.md").write_text(definition)
    draft = SkillStore(source.parent).get(name)
    assert draft.instructions
    assert store.get(name) is None

    record = tmp_path / "workspace" / "feeding.txt"
    record.write_text("Fictional cat, breakfast at 07:00")
    request("install_skill", source_directory=str(source))
    recovery = Path(store.management_status(skill_id)["recovery_directory"])
    snapshots = set(recovery.glob(f"*/{name}/SKILL.md"))
    edit = dict(skill_id=skill_id, path="SKILL.md")
    change = "Ask which feeding times have changed."
    revision = definition + change + "\n"
    with pytest.raises(PermissionError, match="admin_required"):
        request("write_skill_file", actor_user_id=member, content=revision, **edit)
    assert request("read_skill_file", **edit)["content"] == definition
    request("write_skill_file", content=revision, **edit)

    def fresh_read():
        context = ToolExecutionContext(
            task=TaskState(user=runtime.user_store.admin_user().user_id, goal=f"Use {name}."),
            messages=InMemoryMessageQueue(), skill_store=SkillStore(store.skills_dir),
            artifact_resources=runtime.core.artifact_resources, cancellation_checker=lambda: False,
        )
        return read_reviewed_skill({"skill_id": skill_id}, context=context)["instructions"]

    assert fresh_read() == draft.instructions + "\n" + change
    previous, = set(recovery.glob(f"*/{name}/SKILL.md")) - snapshots
    assert previous.read_text() == definition
    request("write_skill_file", content=previous.read_text(), **edit)
    assert fresh_read() == draft.instructions
    assert record.read_text() == "Fictional cat, breakfast at 07:00"


def test_settings_retired_artifact_commands_preserve_files(workspace, tmp_path):
    request, runtime, member = workspace
    skill_id = request("create_skill", name="fixture", description="Fixture", instructions="Read a fixture.")["skill"]["id"]
    root = runtime.core.artifact_resources.shared_directory(skill_id, "artifact.fixture")
    root.mkdir(parents=True, exist_ok=True)
    program = root / "fixture.py"
    program.write_text("print('fixture')\n")
    record = runtime.artifact_store.register(
        artifact_id="artifact.fixture", name="Fixture", description="Disposable fixture",
        owner_user_id=runtime.user_store.admin_user().user_id, project_id="", storage_kind="shared", skill_id=skill_id,
        entrypoint_path="fixture.py", argument_schema={"type": "object"},
    )
    with pytest.raises(ValueError, match="artifact_catalog_retired"):
        request("attach_artifact_to_skill", artifact_id=record.artifact_id, skill_id=skill_id, instructions="Read fixture.py using Bash.")
    catalog = request("skills")
    skill = next(s for s in catalog["skills"] if s["id"] == skill_id)
    assert skill["artifacts"] == []
    assert catalog["legacy_migration_required"] is True
    assert runtime.core.tools.get(record.artifact_id) is None
    with pytest.raises(ValueError, match="artifact_catalog_retired"):
        request("delete_artifact", artifact_id=record.artifact_id)
    assert program.read_text() == "print('fixture')\n"
    assert runtime.artifact_store.get(record.artifact_id) is not None
