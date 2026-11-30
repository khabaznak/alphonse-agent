# Alphonse project instructions

## Project description

Alphonse is an agentic harness for a trusted household assistant: one agent
serving the needs of an entire family. It should help with household
coordination, management, and authorized digital chores while preserving the
family's privacy, history, trust, and context. The architecture may grow into
coordinated specialized agents as family needs grow.

## Repository map

- `alphonse/agent_v2/` contains the Python daemon, core runtime, integrations,
  and interfaces.
- `desktop/` contains the React and TypeScript frontend and its Tauri shell.
- `tests/` contains the Python test suite.
- `docs/` contains architecture, design decisions, operational guidance, and
  rollout plans.

## Desktop UI merge gate

The Critic independently reviews Desktop UI changes against the approved
design before merge. Require an explicit PASS on the final changes. Verify
visual fidelity, layout, and the task's main interactions at representative
desktop and compact sizes. A HOLD or an unverified required state blocks
merge. Re-review visual or interaction changes made after a PASS.

Delegate independent implementation and UI testing when they can run in
parallel. Keep The Critic independent of implementation. Record the rendered
fixture, viewport, observed behavior, and limitations of the review.

## Home Assistant MCP merge gate

For changes to Home Assistant MCP or shared integration and conversation
paths that affect it, delegate independent reviews to [The Tester](.codex/agents/tester.toml)
and [The Critic](.codex/agents/critic.toml). Neither reviewer implements the
change. Start their reviews in parallel when possible. They may share fixtures
and observations after independent checks and must issue separate verdicts.

Require an explicit PASS and a score of at least **9/10 from each reviewer**
on the final candidate before merging. An absent score, a HOLD, a score below
9, or an unverified required scenario blocks merge. Record the revision,
evidence, scores, and limitations in the review. Repeat affected checks and
obtain fresh verdicts after changes that can affect either review. Follow the
[Home Assistant MCP Dojo review](docs/agent-loop/dojo-home-assistant-mcp.md).

## Language-neutral interaction

Alphonse serves people whose languages and ways of expressing themselves cannot
be assumed from the current owner's habits. Do not hardcode Spanish phrases,
or add language-by-language keyword lists, regular expressions, translations,
or intent rules to make a conversational capability work. Such lists are
incomplete, privilege the languages their authors anticipate, and create
inconsistent behavior for everyone else.

Use the LLM's multilingual understanding to interpret requests and formulate
responses; use Jev for bounded judgments where appropriate. Keep the resulting
structured actions subject to language-independent deterministic checks for
actor identity, authorization, scope, time, cancellation, effects, and truthful
completion. Model interpretation alone does not grant authority or prove that an
action happened. Test representative languages and phrasings as examples of
general behavior, not as a vocabulary to encode into production. When existing
phrase-based logic cannot yet be safely replaced, identify the limitation and
its migration rather than claiming general multilingual support.

## Agent-loop direction and Dojo

The owner selected the simpler loop as the sole agent-loop architecture and
directed removal of the V2 and V3 loops. Coordinator issue #230 tracks the Dojo
and the integration and qualification of the simpler loop. Preserve household
data and make unsupported capabilities explicit while the simpler loop develops.

The Dojo assesses Alphonse against realistic, open-route challenges using five
pillars: resourcefulness and improvisation, resilience, accountability, human
understanding, and trustworthiness. Consult `docs/agent-loop/dojo.md` when
choosing, designing, running, or interpreting a Dojo exercise. Use the Dojo
when changes to the agent loop, tools, skills, conversations, or integrations
need behavioral assessment, and when diagnosing a reported real-world failure;
choose a focused relevant exercise and use representative disposable data.

Allow different authorized approaches rather than prescribing a tool sequence
or hardcoding the answer. Judge outcomes against independently observable
evidence, and record failures, unknowns, resource costs, and what was not
assessed. Distinguish simulated providers from real models and actual product
paths; one successful run does not establish general reliability or authority.
Follow the relevant exercise's documented setup and permissions, preserving
household data and applying the existing authorization and effect checks.

For historical context, open `docs/agent-loop/v3-current-state-2026-11.html`
and `docs/agent-loop/simpler-loop-proposal-2026-11.html` in a browser. These are
snapshots from the investigation, not authoritative diagrams of the current
runtime or proof that the proposed loop is implemented. Verify against code.
The evidence and its limitations are documented in
`docs/v3-hierarchical-capd/37-subscription-clock-first-observation.md`,
`docs/v3-hierarchical-capd/38-subscription-mail-prescription-observation.md`,
`docs/v3-hierarchical-capd/38-candidate-recovery-experiment.md`, and
`docs/v3-hierarchical-capd/39-candidate-conversation-integration.md`.

## Decision architecture: System One and System Two

Jev is a model specialized in calibrated decision-making.
Jev is not a large language model: it does not answer ordinary questions,
express opinions, generate prose, devise strategies, or compose tool calls.
Alphonse gives Jev bounded content and explicit decision questions, and Jev
answers using only three primitives: `Noul`, `Choice`, and `Score`.

Jev is exceptionally fast and inexpensive compared with an LLM. Alphonse can
submit many independent questions to it in parallel and receive calibrated
answers in milliseconds. This can shift high-volume decision
and categorization work that previously required an LLM to Jev, including tool
relevance, semantic progress, evidence classification, completion judgments,
and bounded routing choices.

The resulting architecture is inspired by *Thinking, Fast and Slow*:

- Jev provides System One: fast, parallel, calibrated judgments over explicit
  alternatives or criteria.
- Regular LLMs provide System Two: deliberate reasoning, planning, strategy,
  tool-call composition, recovery, and user-facing language.

Keep this division clear when changing the decision architecture. Do not ask Jev for open-ended
reasoning or text generation, and do not spend an LLM call on a bounded
classification that fits Jev's primitives. Jev's answers are a probabilistic
judgment layer, not an authority boundary: deterministic code must continue to
enforce authorization, mutation scope, prerequisites, cancellation, verified
effects, and terminal-state invariants. Jev must not grant permission, execute
tools, or manufacture success from failed evidence.

When changing this decision architecture, consult
`docs/v3-hierarchical-capd/README.md`,
`docs/v3-hierarchical-capd/03-progressive-tool-revealing.md`,
`docs/v3-hierarchical-capd/06-system-one-check-act.md`, and
`alphonse/agent_v2/system_one.py` as relevant to the task.

## Standard skills: accepted target architecture

Follow `docs/standard-skills-contract.md` (issue #32) for new skill work.
Standard Agent Skills packages are the sole user-facing reusable capability unit:
`SKILL.md` plus optional supporting directories. Scripts are ordinary package
resources, never independent tools or mandatory catalog entries. Alphonse-specific
metadata is optional. Do not build another per-script registry.

The harness owns authorized discovery/activation, contained relative resource
loading, package provenance/revisions, runtime readiness and account/data binding
checks. Jev judges bounded relevance; System Two plans and composes native calls;
deterministic code enforces authorization, effects, cancellation and completion.
Generic Bash is trusted host execution, not a filesystem sandbox.

Keep reusable packages separate from live household databases, configuration,
credentials and runtime state. Updates, exports and uninstall must preserve the
contract's data boundaries. Bundled defaults use household-editable copies or
overrides with provenance, conflict handling and rollback. Household programs
remain in user-owned storage; do not adopt them into this repository without an
explicit request. Use minimal disposable fixtures for framework regressions.

## Native tools, skills, and retained legacy resources

Native tools are product code maintained in this repository. Reusable expertise
and generated programs belong to standard Agent Skills packages in user-owned
storage. Scripts use authorized native capabilities and are ordinary files, never
independent tools, Jev candidates or mandatory per-script registrations. Consult
`docs/standard-skills-contract.md`, `docs/skill-script-execution.md` and
`docs/skill-bindings.md` when changing these boundaries.

Legacy Artifact catalog/runtime flows are retired. `legacy_skill_migration` IPC
provides preview, explicit reconciliation, metadata/instruction migration and
rollback. Read `docs/skill-artifact-resources.md` and inspect
`alphonse/agent_v2/legacy_migration.py`, `artifact_resources.py`, `skill_bindings.py`
and `tests/test_legacy_skill_migration.py` before changing migration.

- Household programs, supporting files and runtime data are not product source.
  Do not copy, repair or commit them here unless the user explicitly adopts that
  capability as a native feature. Reproduce framework defects with minimal
  disposable temporary fixtures.
- Migration preserves programs/data in place and never chooses an authoritative
  copy by guessing. Stale/ambiguous locations need explicit reconciliation.
- Preserve original IDs, owners, explicit audiences, schemas, locations and usable
  provenance in recovery records. Migration journals/tombstones are recovery and
  privacy state, never runtime tools or a replacement script registry.
- Enforce contained relative resource/cwd/configuration paths, rejecting traversal
  and symlink escape. Explicit host runtimes and a contained environment's final
  interpreter link remain supported. Generic Bash is trusted host access, not an
  OS filesystem sandbox.
- Skill relevance never grants permission. Deterministic actor-scoped binding,
  package access, revocation, phase effects, cancellation and verified completion
  controls apply independently of the current project.
- New skills need no artifact IDs/registration/schema. Existing private resources
  retain containment/access guards after migration; do not remove tombstones or
  embedded-data lifecycle guards before explicit reconciliation.
- Consider persistence, recovery, containment, skill instructions, authorization,
  IPC, Desktop/TUI, progressive revealing and tests when changing this contract.

# Alphonse Concepts

Alphonse aims to make interacting with Alphonse reliable and easy for every household member. Conversations should be the normal way to interact; people should not need to remember or select a project just to ask an everyday question. Projects, skills, and memory support the conversation rather than acting as mandatory interaction boundaries.

## Conversation

A **Conversation** is the normal way a household or family member interacts with Alphonse. It carries ongoing context throughout the day and handles questions, tasks, and interactions with other family members. It also records which skills were used, or which mix of skills was involved, in solving each task.

## Memory Ledger

A **Memory Ledger** records durable, time-sensitive, and session-level context. Its design should make clear how information is retrieved and updated.

## Project

A **Project** is a well-defined effort with limited scope, duration, and clear goals that Alphonse can track. It may gather relevant context and skills, and support proactive follow-ups when that behavior is defined and authorized. Projects are finite efforts, not the default container for all interaction with Alphonse.

## Skill

A **Skill** supplies reusable expertise or workflows, available wherever relevant. Skills may guide domain reasoning, behavior, communication, recommendations, or operational workflows. Standard skills include instructions and optional scripts/resources. Existing Artifact definitions remain transitional compatibility metadata. A project or ordinary conversation can use one or more skills as needed.

## Shared Repositories

Alphonse needs installed standard skill packages and separate user-owned household data/runtime storage. Existing shared Artifact storage remains supported until explicitly reconciled and migrated under `docs/standard-skills-contract.md`; Alphonse currently has one user.

Skills are the foundational reusable unit. A named combination of skills (previously called a **Personality**) may be useful as a convenience, but does not need to be a separate core concept unless experience shows it is needed.

Alphonse has an initial skill library, installation flow, and Desktop CRUD workspace, but does not yet have a complete standard-skills lifecycle or a fully implemented conversation and memory-ledger model. These concepts describe intended capabilities and direction.

## TypeSafe integration guidance

When designing, reviewing, debugging, or changing Jev/System One integration, use
the installed TypeSafe skill at `~/.agents/skills/typesafe-ai/SKILL.md` and consult
the relevant live TypeSafe documentation it references. Apply its state-design,
atomic-question, probability-handling, and evaluation guidance alongside this
project's deterministic authorization and effect-verification requirements.
