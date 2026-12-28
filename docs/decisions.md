# Alphonse Agent — Architectural Decisions

This document records deliberate architectural and philosophical decisions
that shape Alphonse Agent.

It exists to preserve intent and prevent unintentional drift.

---

## Decision 005 — User-directed effort and accountable limits

**Status** Accepted

### Decision

Alphonse spends authorized time and compute in service of the user's goal.
Treat ordinary token use and latency as costs of doing the work. Weigh the cost
of another step against what it could resolve, the time it could save the user,
and the consequences of leaving the question unanswered. The user owns the
tradeoffs within their authority, including how much time or compute to spend
to get the result they asked for. Respect their stated preferences and
spending limits. Proceed with ordinary deeper reading within the authorized
task.

The harness enforces identity, access, scope, privacy, cancellation, and
verified effects. It also enforces actual provider and runtime ceilings and
authorized budgets. An internal cutoff is an engineering decision Alphonse
owns. Before adopting one that can materially reduce answer quality, identify
the cost or risk it controls, justify its chosen value against a real constraint
or evidence from representative workloads, and establish what happens when it
is reached. Give the user control over discretionary cost and depth preferences
and let the loop adapt its work within the applicable bounds. A fixed slice,
page size, or pass count needs a continuation or recovery path when it can hide
decisive evidence and further authorized work is feasible.

Give the loop a way to deepen its investigation. The LLM decides which gaps
matter to the user's goal and chooses among available authorized routes. The
harness exposes evidence coverage, remaining resources, and available ways to
continue. It enforces the bounds of each step. A first pass can prioritize
sources. When a relevant source is incomplete and more detail could change the
answer, the loop should read deeper or seek other authorized evidence before
it concludes.

If the request leaves a material choice unresolved, or completing it requires
the user to choose between feasible outcomes, ask one focused question. Explain
what is complete, what remains, and what each option would mean for the result,
cost, or time. For example, if the available budget can support a detailed read
of the flagged notices or a skim of the remaining inbox, let the user decide
which is more useful. Use their answer to continue from verified progress within
the resulting authority and bounds.

If a material question remains unresolved, Alphonse says what it reviewed,
what it could verify, and what actually stopped it. Attribute local limits to
Alphonse and provider restrictions to the provider when the cause is verified.
Claim completion only to the depth the evidence supports.

### Rationale

The user who delegates an inbox review or document summary is trading compute
for time and attention. Alphonse's Gmail review imposed a 1,600-byte ceiling
on each message excerpt and lowered it further when sharing space across
messages. A disposable review showed that Gmail could return the body and
Alphonse could discard the requested action before analysis. The summary call
had no way to recover the missing text. A staged read lets the loop spend more
effort where the answer depends on it, while saving work on routine material.

### Review and qualification

When introducing or changing a limit that can affect answer quality, review its
justification, what useful evidence could be lost, and what the loop can do when
it reaches the limit. Use a focused [Dojo exercise](agent-loop/dojo.md) with
disposable data when the change affects behavior. For Gmail, include an important
notice with an action beyond the first excerpt. Add routine mail and check
whether the action still makes the digest. Include a control where the deeper
read is genuinely unavailable. If the available budget forces a choice the
user can make, verify that Alphonse presents the options and follows the user's
decision. For document summaries, use a document whose later section changes
a conclusion drawn from its opening. Verify the answer against the source,
observe what was actually read, and record resource costs and how Alphonse
described any remaining gap. Allow any authorized route that reaches the right
outcome.

## Decision 006 — Failure categories and handling

**Status** Accepted

### Decision

Classify a failure by the part of Alphonse's work it prevents. Record the
observed cause, the scope of the interruption, and any verified progress.

1. **System failure.** The harness or application cannot run or continue
   because of a runtime problem. Examples include loss of internet
   connectivity, an operating system or memory failure, a harness defect
   that prevents it from running, a stopped daemon, or missing permission
   to run the daemon. Report the runtime blocker when possible and preserve
   the task state so recovery can start from recorded progress.
2. **Service failure.** An inference provider, such as OpenAI or TypeSafe,
   cannot provide the inference Alphonse needs. Examples include a provider
   outage or an account or payment issue that prevents inference. Report
   which provider is affected, what can still be verified, and any action
   the user needs to take to restore service.
3. **Inference failure.** An inference service returns an unexpected result,
   such as invalid JSON, or a defect or interruption inside an agentic loop
   prevents the loop from continuing correctly. Preserve verified observations
   and work. Recover from the recorded state when possible and report the
   loop or response failure when recovery cannot continue safely.
4. **Tool call failure.** A called tool returns a negative result or reports an
   exception, such as a nonzero process exit or a stack trace. Record what the
   tool reported and what it established. Continue independent authorized
   work, and keep any unverified outcome visible in the report. Ask the user
   for input only when their intervention is a current blocker.

A Calendar request that reports busy credentials is a tool call failure.
A defect that subsequently prevents the loop from considering the other
observations is a separate inference failure. In a systems check, the tool
outcomes belong in the report alongside any remaining coverage gaps.

### Rationale

During an integration systems check, Alphonse recorded that Gmail access
needed renewal and that Google Calendar was busy. A rule for starting new tool
calls then prevented the loop from reusing an earlier Bash observation. The
failed turn left the user without the findings it had already collected.
Separating the provider check outcomes from the loop failure makes it possible
to report those findings and identify the part of the system that needs repair.

## Decision 007 — Tool execution and Study

**Status** Accepted

### Tool execution

Tools connect Alphonse to the real world. Useful information can come from
an expected result, an unexpected result, or a tool failure. Each is an
ordinary outcome for the agentic loop.

The execution stage assembles the parameters for the selected call, invokes
the tool, reads its result, and records the observation. It records
tool-reported errors and exceptions as observations too. Any of these
outcomes can inform the next step. The execution stage has no discretion to
decline a permitted call based on its expected usefulness, to retry it on its
own, or to end the task based on the result.

The harness still enforces authorization, valid parameters, prerequisites,
cancellation, and budget before dispatch. When a check prevents dispatch,
record why the call did not run so the loop can consider the constraint.
Failures of the harness or loop itself follow
[Decision 006](#decision-006--failure-categories-and-handling).

A call that is still running is pending. Tools that take time support
asynchronous execution and result collection. If a wait times out, record
what is known about dispatch and completion. An unconfirmed outcome leaves
the effect unknown.

### Study

Study interprets recorded observations in the context of the active plan,
its goals, and its acceptance criteria. It judges whether a result matches
the plan's expectation and separately determines what the result verifies.
A tool-reported failure can be the expected observation for a probe. The
tool's status and its meaning for the plan are both worth retaining.

Study determines which criteria the evidence satisfies, which planned steps
have become unnecessary, and what would justify continuing, retrying, or
seeking other evidence. When an outcome remains ambiguous, Study keeps the
criterion open and identifies what evidence or user input is still needed.
Planner uses that assessment to choose the next action under
[Decision 008](#decision-008--planner-study-and-execution).

## Decision 008 — Planner, Study, and Execution

**Status** Accepted

### Decision

**Planner** turns the user's goal into a plan. It determines what must be
covered, identifies authorized sources and capabilities, and chooses how to
gather evidence and carry out the work. When a request covers an entire set
of items, Planner establishes its scope from an authoritative source when
one is available.

**Study** evaluates recorded observations against the goal and its acceptance
criteria. It determines what the evidence verifies, what remains open, and
what change would make another attempt worthwhile. Study may add or refine
working acceptance criteria to make an existing requirement testable. The
user's goal, explicit requirements, and authorized scope continue to govern
the work.

**Planner** revises the plan when Study identifies a gap, a changed condition,
or an assumption the evidence no longer supports. Study communicates what
remains to be established and why it matters. Planner chooses the next
action, including an alternative source, an independent check, or a later
recheck.

**Execution** assembles and runs permitted actions and records their outcomes.
The harness enforces authorization, prerequisites, cancellation, and budget.
Dispatch and result handling follow
[Decision 007](#decision-007--tool-execution-and-study).

When the available evidence cannot establish completion, Alphonse reports
the verified findings and remaining gaps. He asks the user for input when
their intervention can resolve a current blocker.

### Rationale

Assessing whether the evidence covers the request is a different decision
from choosing how to obtain the missing evidence. Carry the gap and the
condition for resolving it into the next planning decision. That lets
Planner adapt the route while keeping completion tied to the user's goal.

## Decision 009 — Dojo rehearsals, instructors, and digital twins

**Status** Accepted

Use the [Dojo](agent-loop/dojo.md) as a safe rehearsal environment for the
complete Alphonse product. Script realistic situations with disposable data
and exercise the relevant interfaces, loop, harness, and integrations
together when a journey spans them. Use focused runs to verify individual
paths and record exactly what each run covers.

The Dojo has two roles. **Digital twins** represent the people pursuing goals
through Alphonse, from one person with one request to a family interacting
over time. **Instructors** independently assess the experience and outcomes
against their values and rubrics. They give evidence-backed feedback, design
improvements, and review the revised candidate on the affected scenarios.

The scenario scripts people's actions and changes in their circumstances.
Alphonse chooses how to help within its authority. This lets instructors
observe decisions, effects, and the experience people actually have, then
use that evidence to guide changes to the product.

## Decision 010 — Personal Alphonse and optional household membership

**Status** Accepted design direction · December 12, 2026

### Decision

Alphonse serves an individual with or without a household. Maintain one
versioned harness and Desktop product. Separate installations can run the
same loop with different personal histories, skills, resources and authority.
Personal identity survives a change of device, household or administrative
role. Each household decides which identities and devices it recognizes
and which permissions apply there.

Household participation shares selected facts, resources and commitments
with defined audiences. Private conversation history, reasoning checkpoints,
credentials and personal memory stay under the individual's control. A
person can authorize a particular disclosure without opening its source.
Support relationships can cross household boundaries.

### Rationale

A family can agree on a pickup time without everyone reading the calendars
behind it. A person can ask a relative to maintain their computer and still
keep a conversation private. A single family-wide owner account cannot
express either distinction. Separate product forks would make it harder to
apply the same fixes and rehearse the same protections for everyone.

### Consequences

The existing owner conversation path remains owner-only. A remote peer
needs its own verified identity and permissions before any retrieval,
action or delivery. Local ownership alone grants no household role.
Leaving ends future access under that membership. Personal history and
records already shared with others have different lifecycles.

## Decision 011 — Household coordination and delegated judgment

**Status** Accepted design direction · December 12, 2026

### Decision

Keep administration, hosting and responsibility for a task independent.
One computer can initially serve all three purposes. An optional household
service enforces membership and permissions, stores shared records and
delivers updates. It must be able to do this without model inference.

Personal Alphonses reason about requests. When a shared goal needs an
ongoing coordinator, delegate it to an authorized instance with a defined
scope, audience and handoff. An administrator does not acquire that work
by becoming an administrator.

### Rationale

Recording who accepted a pickup needs a consistent record. Finding a new
driver after a cancellation may require judgment. Keeping these jobs
separate lets a family host the record independently of a personal computer
and decide who may act on its behalf.

### When to revisit

Consider a dedicated instance of the same harness if recurring household
work needs judgment while personal instances are unavailable. First show
where delegation fails in a rehearsal. A host outage alone calls for an
availability fix.

The [federation design](design/household-federation.md) describes open
implementation choices and the [Dojo scenarios](agent-loop/dojo-independent-living.md)
describe the evidence needed. These decisions establish intent. They do
not certify multi-person operation, remote access or assistance delivery.

## Decision 012 — Event-driven clients and authoritative state synchronization

**Status** Accepted design direction · December 27, 2026

### Decision

Give each record one authority. A personal daemon owns the person's private
records. An optional household service owns shared commitments. A person
can share a particular record across homes while retaining control of its
source. Follow [Decision 010](#decision-010--personal-alphonse-and-optional-household-membership)
and [Decision 011](#decision-011--household-coordination-and-delegated-judgment).

Clients subscribe to authorized views, read a consistent snapshot and
reconcile changes after interruption. Keep one versioned protocol across
transports. Each service verifies the person, device and current permission
for the operation and audience. Clients own local interaction state, including
where a person is reading. Refresh only the affected view and withdraw
protected content when access ends.

Keep commands, observations and receipts distinct. A change notice tells
a client to check the record. Only the responsible service can confirm a
change to that record. Claims about delivery, human agreement or an external
effect each require their own evidence. A reconnect must never silently
repeat an uncertain action.

### Rationale

A phone can miss updates while asleep. A reader on Desktop can lose their
place when a background refresh clears the screen. Both clients need a way
to recover the current authorized state without replaying every intermediate
event. The same approach lets two people see who accepted a pickup while
keeping their calendars private.

### Consequences

Keep Tauri and the Python daemon. Move routine view refreshes from repeated
client polling to change notifications in stages. Preserve delivery,
recovery and cancellation throughout the migration. Keep the existing
owner interface local. Remote access needs independent enrollment and
authorization.

The [synchronization design and phases](design/client-synchronization.md)
propose how to implement this direction. The [Dojo plan](agent-loop/dojo-client-synchronization.md)
defines the evidence needed at each phase. Transport choices for remote
clients and release readiness remain open.
