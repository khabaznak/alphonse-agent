---
name: skill-authoring
description: Draft or review a reusable skill, plan a safe revision and help an administrator install or update it when supported.
---

# Skill authoring

Capture a repeatable workflow that can work across conversations. A draft
request ends with a reviewable draft. It gives no permission to install,
run scripts, connect accounts or make external changes.

## Write the smallest useful package

Use a directory matching the skill name and a `SKILL.md` file. For example,

```yaml
---
name: warranty-checklist
description: Prepare a warranty checklist from a receipt and coverage terms.
---
```

Follow the header with concise instructions. Describe inputs, handling of
missing facts, an example, and a way to verify the outcome. Use a lowercase
hyphenated name and a nonempty description up to 1,024 characters. Keep
live records, private details, credentials and machine settings outside the
package. Use fictional examples and blank templates.

Add scripts, references or assets only when useful. Document relative paths,
requirements, effects and recovery. For resource changes, consult the
[resource guide](references/resource-authoring.md) if accessible. Check
the capabilities available here before relying on files, tools or accounts.

## Review and deliver

Check the format and links. Propose a representative test with disposable
data and a missing input or near miss. Run checks only when authorized and
available. Report separately what was tested, observed and left unverified.

For revisions, inspect the current package or request the relevant source.
Show the focused change. Preserve unrelated edits, prior versions and
separate household data. Flag conflicts before replacement. Bundled defaults
need a household copy.

Use an available administrator workflow for authorized publication. If
unavailable here, provide the draft or patch and explain the handoff.
In Desktop Settings → Skills & appearances → Manage packages, an administrator
can create an instruction-only skill with **New skill**, import a directory
with **Install package**, or
select a bundled skill and choose **Package → Customize for household**
before editing. Verify the saved revision and fresh use before claiming
success. A rollback restores package files only.
