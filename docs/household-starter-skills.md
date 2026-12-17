# Household starter skills

A clean store exposes seven [bundled packages](../alphonse/agent_v2/builtin_skills/)
without an active project or connected account. The packages supply guidance.
Accounts, tools and permission to act are separate.

| Package | What to ask for | Important limit |
| --- | --- | --- |
| [family-calendar](../alphonse/agent_v2/builtin_skills/family-calendar/SKILL.md) | Show an agenda or prepare a change to an existing event. | The owner needs managed Google Calendar access in private Desktop conversation. Editing needs separate access and approval. |
| [family-coordination](../alphonse/agent_v2/builtin_skills/family-coordination/SKILL.md) | Find gaps in a pickup plan, propose a backup or draft a handoff. | Check school authorization separately from a driver's availability and agreement. |
| [meals-groceries](../alphonse/agent_v2/builtin_skills/meals-groceries/SKILL.md) | Suggest dinner or combine quantities for a shopping list. | Count confirmed stock and planned leftovers once. Ordering needs a separate authorized service. |
| [home-care](../alphonse/agent_v2/builtin_skills/home-care/SKILL.md) | Plan upkeep or turn observed symptoms into a technician brief. | A brief can proceed with an unknown model. Equipment-specific advice needs the right manual. |
| [household-administration](../alphonse/agent_v2/builtin_skills/household-administration/SKILL.md) | Check bills, deadlines, receipts or warranties. | Reconcile duplicate records before adding totals. A checklist leaves payment pending. |
| [project-management](../alphonse/agent_v2/builtin_skills/project-management/SKILL.md) | Plan a finite effort or compare results with saved goals. | An informal plan needs no project. For existing work, check status in ProjectStore and goals in `project_config.json`. |
| [skill-authoring](../alphonse/agent_v2/builtin_skills/skill-authoring/SKILL.md) | Draft a reusable workflow or review a revision. | A draft leaves the installed library unchanged. Publishing needs a supported administrator workflow. |

[Reminders and timers](desktop-timers.md) are native capabilities available
without installing a skill. The [Time Management trial](agent-loop/evidence/skills-419-wave2/review.md)
keeps its experimental guidance outside the seven bundled packages.

## Using skills in a conversation

Ordinary conversation can draw on general reasoning and available native tools.
To request specific guidance, use the exact package name in the request.
For example, “Usa meals-groceries y family-coordination para planear las cenas
de los días de entrenamiento.” The [owner loop](skills-activation.md) verifies
each named lookup. A related topic or friendly label alone does not establish
that Alphonse loaded a particular package.

For Calendar, connect **Google Calendar** under **Settings → Integrations**
and grant access to the exact calendar. For edits, also connect **Google
Calendar editing** for that calendar on the same account. Review the proposed
change in Desktop. Only claim an edit after verifying the update. A change to
the event leaves any appointment with a service provider unconfirmed.

The owner sees the agenda. The model gets status only. When planning pickups,
use other authorized evidence or ask for the relevant windows. Missing or
partial coverage leaves availability unknown. The [managed Calendar
path](family-calendar.md) does not create events or check exact free/busy.
The former package script returns a migration error.

## Add or revise a household package

1. Stage a directory matching the frontmatter name in `SKILL.md`. Review the
   source, license, dependencies and effects. Validate the [package format](skills-package-format.md)
   and exercise the workflow on disposable data. Include a near miss.
2. Keep only reusable instructions, scripts, references and static assets.
   Store private records, credentials and host configuration separately.
   See [account and data bindings](skill-bindings.md).
3. In Desktop, an administrator opens **Settings → Skills & appearances →
   Manage packages**. Choose **New skill** for instructions alone or
   **Install package** for a complete directory. Installation never runs
   package scripts or installs dependencies.
4. For a bundled skill, choose **Package → Customize for household** before
   editing. Compare the current definition with proposed changes. Preserve
   local edits and review conflicts explicitly. See [revision and recovery](skill-maintenance.md).
5. Verify the saved definition and any resource files. Test the revised
   guidance in a fresh conversation. Keep external effects, execution checks
   and installation evidence separate.

The storage API `SkillStore.install_directory` is suitable for trusted tests.
Use the administrator surface for a running household. The
[standard skills contract](standard-skills-contract.md) describes package
boundaries and the [execution guide](skill-script-execution.md) describes
skill-scoped execution on hosts that support it.

## Verification

- [Clean-store tests](../tests/test_household_starter_skills.py) check the
  package set, readable links and a disposable third-party round trip.
- [Distribution tests](../tests/test_skill_distribution.py) build and install
  a wheel from the source distribution and check resource bytes away from
  the checkout.
- [Settings tests](../tests/test_desktop_settings_workspace.py) exercise the
  administrator handoff, including revision, access denial, fresh instruction
  reads and recovery. These use a fictional draft and in-process IPC dispatch.
- [Owner-worker tests](../tests/test_owner_named_skill.py) cover explicit
  requests, withdrawal and multiple lookups with synthetic packages. These
  checks alone cannot establish whether a model applies the guidance well.

Use the [Dojo](agent-loop/dojo.md) for a paired comparison with and without
explicit guidance. Change the pickup driver and correct pantry stock after
the first plan. Check revised handoffs, meals and quantities, and confirm no
message or purchase occurred. In a project review, compare stale active notes
against a paused registry entry. Check that a draft move plan considers
elevator availability before committing to movers. Record observed skill
reads, outcomes, delivery, unresolved gaps, usage and independent verdicts.
