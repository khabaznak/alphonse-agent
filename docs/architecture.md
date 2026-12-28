# Alphonse Architecture

For the proposed separation of personal installations, household hosting
and mobile clients, see [Household federation](design/household-federation.md)
and [Decisions 010 and 011](decisions.md#decision-010--personal-alphonse-and-optional-household-membership).
The current conversation loop serves the authenticated owner.

[Decision 012](decisions.md#decision-012--event-driven-clients-and-authoritative-state-synchronization)
sets the direction for event-driven clients. The [synchronization design](design/client-synchronization.md)
describes today's Desktop polling, the proposed protocol and the phased
migration to subscriptions.

## Overview

Alphonse is the agent runtime. It interprets messages, transitions state, and produces
intentions. Everything else is I/O. Telegram, Web UI, CLI, and future A2A channels are
extremities that send normalized messages into Alphonse and receive formatted responses.

The same message should take the same path through the interpreter regardless of channel.

## Boundaries

### Agent Core (Alphonse)
- Interpreter, FSM, signals, senses, actions, intentions, narration.
- No HTTP, templates, or UI dependencies.
- Owns the message-in to routing-decision flow.

### Extremities (I/O Channels)
- Telegram, Web UI, CLI, A2A, and future integrations.
- Responsible for receiving messages, normalizing into `MessageEvent`, calling the
  interpreter, and formatting outputs.
- Must not mutate FSM state directly or bypass the interpreter.

### Infrastructure
- Server hosting, config, env, logging, workers, and storage.
- Provides runtime and transport wiring, not intelligence.

## Web UI Positioning

The Web UI is an extremity. It observes and interacts with Alphonse the same way as
Telegram. It must not bypass the interpreter/router.

Short-term it can remain in-process as an extremity; long-term it should be a separate
service that communicates via a clear API boundary.

## Naming and Mental Model

Alphonse is the brain. Extremities are senses and hands. The interpreter routes all
messages. UIs are clients, not owners.

## Proposed Structure

```
alphonse/
  core/
    interpretation/
    nervous_system/
    actions/
    intentions/
    mediation/
    nervous_system/senses/
  extremities/
    telegram/
    webui/
    cli/
    a2a/
  infrastructure/
    server/
    workers/
    config/
interfaces/
  webui/
scripts/
docs/
```

## Channel Integration Blueprint

For a reusable implementation template (adapter, policy, ToolSpec/runtime tool wiring,
deterministic auth gates, timed follow-ups, and testing), see:

- `docs/channel_integration_blueprint.md`

## Observability and Harness

For graph-layer observability design, retention policy, and operational diagnostics:

- `docs/observability_and_harness.md`

### Failure categories

[Decision 006](decisions.md#decision-006--failure-categories-and-handling)
defines how Alphonse classifies and handles failures. System failures stop
the harness or application from running. Service failures prevent an
inference provider from serving a request. Inference failures arise from an
unexpected inference response or an interruption within the agentic loop.
Tool call failures are outcomes from attempted tool operations. A failed
integration check supplies evidence for the report. A subsequent loop failure
has its own cause and scope.

### Planner, Study, and Execution

Planner establishes scope from authorized sources and selects the next action.
Execution assembles the parameters, dispatches permitted calls, and records
their results. Slow calls can remain pending, and completed failures supply
observations. Dispatch remains subject to the harness's deterministic checks.
[Decision 007](decisions.md#decision-007--tool-execution-and-study)

Study evaluates the observations against the user's goal and acceptance
criteria. It identifies which outcomes are verified, what remains open, and
what would justify another attempt. It can refine working acceptance criteria
within the original request. Planner uses that assessment to select the next
action or prepare a response that accounts for the verified findings and gaps.
[Decision 008](decisions.md#decision-008--planner-study-and-execution)

These responsibilities share a model decision path in the current simpler
owner-conversation loop. `run_candidate` supplies Study instructions when
the path supports Study and there are observations or recorded refusals. It
carries working checks forward in the checkpoint and dispatches selected tools
through the harness. Study's working-check update writes task-local criteria.
Subsequent model decisions use those criteria when choosing actions.
[Owner loop](../alphonse/agent_v2/core/intelligence/simple_loop/single_loop_candidate.py)

In direct Desktop owner conversations, Planner can request a read-only snapshot
of enabled household settings, managed connections owned by the actor, and the
actor's configured MCP servers. The snapshot groups entries by provider and
configured capability. It excludes connection identifiers, credentials, other
members' managed accounts, and connection details. This is evidence of
configuration. Health and delegated account access require the relevant tools
and their existing grants.
[Owner inventory](../alphonse/agent_v2/core/intelligence/simple_loop/owner_integration_inventory.py)

## V2 Persistence

Alphonse v2 uses one local, WAL-enabled SQLite database for relational state. Separate
tables retain their own schemas and lifecycles: identity and settings, projects,
channel-to-project selections, project memory sessions and bindings, inbound and outbound queues, conversation events and cursors,
questions and task checkpoints, scheduled tasks and executions, automations,
communication threads, integrations, asset metadata, and artifacts.

SQLite conversation events are the canonical user-visible timeline. Markdown ledgers
are intentionally a different projection: complete append-only audit history stored
per project memory session. Model prompts receive a bounded projection composed from
the latest project summary, active-session summary, and recent visible session events;
they never load the complete ledger. The administrator-controlled default budget is
approximately 4,096 tokens. Binary attachments, project files, user/project context,
and agent configuration also remain on disk; relational tables store their metadata
and paths.

The daemon evaluates a fixed 30-day retention policy daily for terminal operational
rows. Pending and retryable work, conversation events, and Markdown memory are never
removed by this policy. Checkpoints store actionable task state but do not embed the
Markdown ledger; resumed tasks retain the memory-session ID stamped when the original
message was queued. Closed and legacy ledgers are available through bounded
`native.search_memory` retrieval rather than automatic prompt injection.

Users manage project-shared sessions with `/sessions`, `/session`, `/session new
<name>`, `/session <name-or-id>`, and `/session close`. Active session selection is
stored independently for each user/integration/channel/thread/project combination.

Users and projects can enqueue concurrently. SQLite WAL, a busy timeout, consistent
transactions, and per-scope ledger locks protect those writes. CAPD task execution is
still serial; parallel CAPD processing is a separate future capability.
