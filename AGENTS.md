# Alphonse project instructions

## Project description

Alphonse is an agentic harness for a trusted household assistant. The goal is
to give the whole family one assistant for everyday coordination, household
management, and authorized digital chores while protecting privacy and
preserving household history and context. Specialized agents may support that
assistant as the household's needs grow.

Follow [information ownership and continuity](docs/philosophy.md#information-ownership-and-continuity).
Keep durable household history accessible independently of inference providers.
For changes to data flows, identify what leaves the device, under whose
authority, how long each copy lives and how access ends. Test withdrawal and
preserve each person's privacy across provider changes, exports and restores.

The five values we seek to cultivate in Alphonse's behavior are resourcefulness
and improvisation, resilience, accountability, human understanding, and
trustworthiness.

## Repository map

- `alphonse/agent_v2/` contains the Python daemon, core runtime, integrations,
  and interfaces.
  - [alphonse/agent_v2/evaluation/](alphonse/agent_v2/evaluation/) contains the
    Python Dojo exercise runners and other evaluation code.
- `desktop/` contains the React and TypeScript frontend and its Tauri shell.
- `tests/` contains the Python test suite.
- `docs/` contains architecture, design decisions, operational guidance, and
  rollout plans.
  - `docs/agent-loop/` contains the [Dojo guide](docs/agent-loop/dojo.md),
    [scenario write-ups](docs/agent-loop/), and
    [recorded exercise evidence](docs/agent-loop/evidence/).

## Agentic Team and Structure

Use [GitHub Project 4](https://github.com/users/khabaznak/projects/4/views/1) to
track work that spans multiple issues. The coordinating agent maintains a
coordinating issue with the shared outcome, acceptance criteria, dependencies,
and integration progress. Assign independent issues to implementation agents
so they can progress in parallel. Give each agent a clear scope and ownership
of the files or interfaces it changes. The coordinating agent brings the changes
together and verifies the combined result. Follow the
[GitHub Projects workflow](docs/github-projects.md).

### The Critic

Use [The Critic](.codex/agents/critic.toml) as the project's independent UX
review persona. The Critic applies our standards for usability, visual fidelity,
and clear interactions. During design, The Critic can create HTML mockups that
show how an interface should look and behave. During review, The Critic checks
the rendered experience against the approved design, scores its fidelity, and
verifies that users can complete the main tasks and understand what happened.
Keep The Critic independent of the implementation under review.

### The Tester

Use [The Tester](.codex/agents/tester.toml) for independent end-to-end reviews
where required. The Tester exercises normal product entry points, verifies
outcomes against observed evidence, and reports regressions, limitations, and
a separate verdict. Run The Tester and The Critic in parallel when their work
is independent.

### The Sensei

Use [The Sensei](.codex/agents/sensei.toml) as the independent reviewer of
Alphonse's behavior in the Dojo. The Sensei scores ownership, insight,
resilience, accountability, resourcefulness, proactiveness, and creativity
against observed evidence. The review explains what Alphonse should have done
given what it knew and identifies a reusable improvement to exercise in the
Dojo. Keep The Sensei independent of the implementation under review.

### Flo the minimalist

Use [Flo the minimalist](.codex/agents/flo.toml) as the independent reviewer
of the agent loop and harness in project design reviews and Dojo rehearsals.
Simplicity is a design value for the harness. Flo asks what each preset buys,
which decisions the model can make from evidence during the task, and how
to test a simpler design with household protections enforced. Keep Flo
independent of the implementation under review. See the
[Dojo review guide](docs/agent-loop/dojo.md#harness-review-by-flo).

### Suit

Use [Suit](.codex/agents/suit.toml) for independent reviews of provider terms
in integration designs and Dojo rehearsals. Bring him in when a change affects
who can use a service, how Alphonse accesses it, or where household data goes.
He checks current official terms for OpenAI, TypeSafe and any other providers
involved, cites the relevant clauses and recommends a fix or a focused
question for counsel. Keep his [advisory review](docs/agent-loop/dojo.md#provider-terms-review-by-suit)
independent of implementation.

### The Dojo

Use the [Dojo guide](docs/agent-loop/dojo.md) to rehearse realistic situations
in disposable environments, assess changes to Alphonse, or diagnose a reported
failure. [Digital twins](docs/agent-loop/dojo.md#dojo-roles) play the people in
the scenario. Instructors independently evaluate how Alphonse helps them.
Exercise the relevant product paths and give Alphonse a goal it can pursue
through different authorized approaches. Compare outcomes with independently
observable evidence. Record failures, unknowns, resource costs, and the scope
of the run, including which providers were simulated, which models ran, and
which product paths were exercised. Follow the exercise's documented setup and
permissions.

Keep representative life scenarios, their data, and their expected outcomes in
the Dojo. Use instructor feedback to improve the UI, loop, harness, and
integrations. Recheck affected scenarios on the revised candidate. Production
behavior should compose reusable capabilities from the user's goal and
authorized evidence.

## Dojo behavior gate

Require The Sensei's explicit PASS on the final candidate for each required
Dojo scenario before accepting an agent behavior change. A HOLD or unverified
required behavior blocks acceptance. Recheck affected scenarios when the
candidate changes in a way that could alter a reviewed behavior. Record The
Sensei's evidence and verdict alongside the exercise results.

## Desktop UI merge gate

The Critic independently reviews Desktop UI changes against the approved
design before merge. Require an explicit PASS on the final changes. Verify
visual fidelity, layout, and the task's main interactions at representative
desktop and compact sizes. A HOLD or an unverified required state blocks
merge. Re-review visual or interaction changes made after a PASS.

Delegate independent implementation and UI testing when they can run in
parallel. Keep The Critic independent of implementation. Record the rendered
fixture, viewport, observed behavior, and limitations of the review.

## Language-neutral interaction

Use the model’s multilingual understanding for conversational intent and
replies. Keep language-specific phrase lists out of production intent handling.
Test the behavior with representative languages and phrasings.

## Simpler loop

The simpler loop runs owner conversations. The daemon claims the task, the
owner conversation processor supplies context and tools, and `run_candidate`
drives the repeated decisions. The task checkpoint records decisions, tool
observations, and resource usage. See the [owner processor](alphonse/agent_v2/core/intelligence/simple_loop/owner_read_processor.py),
[loop](alphonse/agent_v2/core/intelligence/simple_loop/single_loop_candidate.py),
and [checkpoint](alphonse/agent_v2/core/intelligence/simple_loop/owner_atomic_checkpoint.py).

1. **Build context.** Assemble the current request, relevant conversation
   history and corrections, accessible evidence, and available tools.
2. **Plan.** Planner establishes scope from authorized sources and chooses
   the next action in service of the user's goal.
3. **Execute and record.** Execution runs the permitted action and records
   its outcome. The harness checks authorization, arguments, prerequisites,
   cancellation, and budget.
4. **Study.** Assess what the evidence verifies, what remains open, and what
   would make further work worthwhile. Refine working acceptance criteria
   as needed within the user's goal and scope. Feed that assessment back to
   Planner for the next action.
5. **Respond or stop.** Apply the relevant completion and delivery checks
   before handing off an answer or question. Record a blocker or cancellation
   when work cannot continue. Keep claims about effects tied to verified results.

Planner and Study are distinct responsibilities within the simpler loop. A
straightforward request can end after the first decision. A harder request
can use several steps and adapt as evidence arrives. Follow
[Decision 008](docs/decisions.md#decision-008--planner-study-and-execution).

Use Jev for bounded judgments. The LLM plans, studies evidence, and writes
replies. The harness requires evidence before claiming an effect.

Use [Decision 006](docs/decisions.md#decision-006--failure-categories-and-handling)
to distinguish system failures, inference service failures, inference and loop
failures, and tool call failures. Keep verified observations available for
reporting. A failed check belongs in the result when the user asks Alphonse
to diagnose a system. Continue independent authorized checks and report any
remaining gaps and current blockers that need the user's help.

Follow [Decision 007](docs/decisions.md#decision-007--tool-execution-and-study)
when designing tool calls. Record tool-reported failures alongside other
outcomes. Keep the harness authorization and cancellation checks at dispatch
and preserve uncertainty about effects.

## User-directed effort and accountable limits

Follow [Decision 005](docs/decisions.md#decision-005--user-directed-effort-and-accountable-limits)
when adding or changing limits on evidence, model calls, tool use, or task
continuation. Document the constraint or evidence behind the limit and how the
loop can recover when it hides information that could change the answer. Use
the user's authorized time and compute for material follow-up work. When the
user needs to decide a material tradeoff, report verified progress, explain the
options and their consequences, and ask a focused question. Preserve
deterministic authority and cancellation checks. If a limit still prevents
completion, Alphonse reports what it verified and takes responsibility for its
own stopping point. Exercise changed behavior with a focused Dojo scenario.

## Developer skills

- **TypeSafe.** Install and use the [TypeSafe skill](https://docs.typesafe.ai/agent-skill)
  when designing, reviewing, debugging, or changing Jev integration. Follow the
  live documentation linked by the skill. Alphonse's integration is in
  [system_one.py](alphonse/agent_v2/system_one.py).

## Working on tools and skills

When changing native tools or Alphonse's skill support, consult the
[standard-skills contract](docs/standard-skills-contract.md),
[script execution guide](docs/skill-script-execution.md), and
[account and data binding guide](docs/skill-bindings.md). For changes to legacy
resources, also consult the [migration guide](docs/skill-artifact-resources.md)
and [migration tests](tests/test_legacy_skill_migration.py).

Keep household programs and runtime data in user-owned storage. Reproduce
framework defects with minimal disposable fixtures. Adopting a household
program into product source requires the user's explicit request.

## Conversation entry point

Keep everyday conversations usable without an active project. See the
[Alphonse concepts glossary](docs/alphonse-concepts.md).

## Tasks and input requests

- A **task** is an outcome Alphonse has taken responsibility for. Use that
  commitment to decide what belongs in the task list and what counts as open
  work.
- An **input request** is a specific answer or decision from the user that
  still enables a concrete next step. Include it in **Needs your input** only
  while that next step remains available and depends on the user's response.

Keep past failures and obsolete questions available in conversation history
or recovery as appropriate.
