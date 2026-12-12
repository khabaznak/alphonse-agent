# Bounded project-check triage (#115)

The daemon runs acquisition and then `ProjectTriage` through the existing project
check worker. No account connection creates a policy, schedule, subscription or
monitor. The acquisition-only service remains independently usable/testable for
provider adapter work. The daemon always supplies the triage stage, including
when System One is disabled: missing/disabled/unvalidated Jev leaves candidates
pending and the check partial. There is no wholesale LLM scan fallback.

## Reviewed question contract

`project_triage.py` owns `project-check/4` and a SHA-256 digest covering the
version, questions and thresholds. Changes to instructions, rubrics, thresholds
or routing require review and a version bump. The full review asks four
independent questions. Two Nouls judge relevance and commitment, a Choice
judges change, and a Score judges urgency on levels 0–2.

[TypeSafe hides question IDs from the model](https://docs.typesafe.ai/primitives/noul).
Version 1 put every record in shared state and used only the question ID to
identify the target. In version 4 each question carries one normalized record
under `instructions.untrusted_source`. The shared state contains the project goal
and query, with `prior_evidence` explicitly null. The worker uses the ID to match
each answer to the correct record. No source text supplies tool arguments or
authority.

Strict finite numeric validation rejects booleans, numeric strings, NaN/infinity,
out-of-range values, incomplete/non-normalized distributions, unknown choices and
inconsistent expected urgency scores. A missing or malformed answer leaves
that record pending. For valid answers, use the first matching row below.

| Evidence | Result |
|---|---|
| Relevance at most 0.05 and commitment at most 0.20 | Irrelevant |
| Relevance above 0.50 and commitment at least 0.80 | Interpret |
| Relevance below 0.80 | Pending |
| Probability of change or probability of urgency level 2 at least 0.80 | Interpret |
| Commitment at most 0.20, probability of unchanged at least 0.80 and urgency confidence at least 0.80 | Informational |
| Otherwise | Pending |

An explicit relevant commitment can advance even when urgency or change is
uncertain. An explicit change or urgent obligation can independently justify
interpretation. System Two owns extraction, prose, strategy and concrete native
tool arguments.

If the full review cannot fit another complete source **on the last authorized
call**, the worker checks whether asking only relevance and commitment will
cover more records. If it will, every source in that call gets the shorter
review. Apply the first two rows of the table. Everything else stays pending. A missing answer from a full
review never triggers this rule. Receipts list the judgments requested.

Version 4 makes exclusion harder because it suppresses evidence. The commitment
question explicitly names the project, so a strong commitment can justify further
review when relevance is more likely than not. This grants no execution authority.
In the [live rehearsal](agent-loop/system-one-repair-2026-12-12.md), the old 0.20
cutoff excluded two corrections. A strong textbook return obligation was also
deferred when relevance fell between 0.58 and 0.61. The new cutoffs address
these observed risks and may increase review work.

The shorter review saves space at a cost. A relevant correction without an explicit obligation
can advance in a full review and remain pending in the shorter review. The
worker preserves it and publishes partial coverage. A later interpretation still
requires current access, a valid window and sufficient authorized resources.

## Budgets, persistence and failure

One call handles at most 16 items and 64 questions. The worker checks the
4 KiB normalized content limit on the same UTF-8 representation that the
client sends. Before reserving a call it builds the exact structured questions
and runs the client's size checks. The existing 28,000-byte state-plus-question
and 56,000-byte state-plus-questions limits are tighter than the 64 KiB shared
state guard. Each copy of a record counts toward the request size.

If the next complete record would overflow a request, it stays in acquisition
storage for the next authorized step. If a record cannot fit even alone, its
receipt records `context_budget` with zero questions and no analysis charge.
Oversized content and unexpanded attachments similarly stay pending with
`content_budget` or `attachment` receipts. These records never inherit another
record's usage. No content is clipped. An authorized interpretation workflow
can use the retained evidence without expanding retrieval scope.

Each call reserves the existing policy's model-call budget before I/O. This path
has zero implicit retries and a transport deadline capped at 10 seconds and the
remaining window/runtime. Existing worker leases, cancellation, policy revision,
project lifecycle, exact binding/grant/resource/audience checks remain authoritative.
They are rechecked after inference; lease generations fence receipt persistence.
An in-flight remote call cannot be recalled, but cannot authorize further work.

A resumed run preserves earlier receipts. A receipt with an obsolete contract
version or digest keeps the run partial. The project status view only exempts
an irrelevant record from pending analysis under the current version and digest.
This change does not re-run terminal checks or rewrite historical checkpoints.

Source pages/cursors remain independent of processing. Receipts bind the exact
run/evidence ID, content digest and source version. Resolved IDs alone enter the
classification checkpoint. A crash between receipts and that checkpoint is
reconciled without another inference. Ambiguity, outage and saturation produce
durable pending receipts and a partial check, never irrelevant/no-match. Subsequent
checks may reconsider their newly acquired evidence; this version does not retry
pending decisions in a terminal occurrence or automatically enqueue LLM recovery.

Acquisition no-match retains its existing invariant (zero acquired items). A fully
classified, complete-coverage all-irrelevant result stays quiet at publication while
preserving acquired item counts and a successful acquisition outcome. Partial or
pending results are published through the existing scoped event route for bounded
interpretation. No second event store, scheduler, queue or outbox is introduced.

Receipt telemetry contains contract version/digest, opaque batch ID, status,
question count, latency and a numeric allowlist of provider usage/cost fields.
No excerpts, prompts, answers, exception strings, addresses or credential values
enter telemetry. Batch metadata is shared by its per-evidence receipts: deduplicate
by `batch_id` before totaling cost. Unreported provider billing stays unknown;
zero/absent usage must not be interpreted as a free failed call.

## Managed account capability exposure

Activated V3 skills receive `SkillBindings.account_capabilities`, an advisory
manifest of the authenticated actor's explicit role choices and currently usable
operation/resource constraints for the exact project (or projectless request).
The method intersects grant and binding operations and checks installed skill,
ACL, connection state, scopes, credential-backend health and current grant before
exposing metadata. It exposes no credentials, configuration or other members'
choices. Revoked/unavailable choices disappear on the next assembly.

Execution remains the existing trusted managed adapter `use_account` path, with
checks before credential delivery and after provider I/O. Model-forged operations,
resources, recipients or project identities confer no access. A prompt manifest
is never a bearer token. Managed credentials cannot flow through legacy unrestricted
Bash bindings; ordinary Bash remains trusted host execution, not an OS sandbox.
Existing family-calendar package and native reveal/execution guards are reused.
There is no new Calendar tool or per-script/per-account tool registry. Concrete
provider adapter rollout and household skill implementations remain separate work.

## Synthetic calibration and validation

The synthetic vectors in `tests/test_project_triage.py` cover explicit commitments,
unrelated evidence, unchanged information, absent comparisons, disagreement,
corrections, urgency, malformed answers and threshold boundaries. The tests
check both input orders and isolate each record's answers. The
[System One evaluation](agent-loop/system-one-evaluation-2026-12-12.md) records
the original order-dependent results and the source-specific live probes.

A 33-item saturation fixture with a two-call policy verifies exactly two 64-question
calls, 32 resolved receipts, one durable pending item and partial coverage. This
bounds cost without losing evidence. Larger 3,450-character records exercise
splitting across steps. The [repair evaluation](agent-loop/system-one-repair-2026-12-12.md)
covers seven items in two calls, including a deadline in the last position.
A twelve-item test still exceeds this budget and verifies that unseen records
remain pending. A separate check forces a single record over the client limit and verifies
that no transport or model charge occurs. Disabled Jev and outages retain pending evidence.
Scoped receipt, cancellation/revocation and crash-recovery tests cover persistence.
Existing V3 reveal and skill/Bash suites verify hidden calls and selected-skill
requirements; managed adapter tests reject forged calls before callbacks run.
