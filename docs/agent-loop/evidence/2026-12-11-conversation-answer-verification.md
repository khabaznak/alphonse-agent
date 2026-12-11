# Conversation answer verification

The candidate starts from `35c6aa28`. The code and test diff SHA-256 is
`8d44c6ffcf713ab93ff344c4488152b497e031a0e5f5457f112ea3a9f18612ff`.
The December 11, 2026 exercise used a disposable owner, fictional messages,
SQLite checkpoints, and the Desktop owner IPC from ingress through draft
pickup, client acknowledgement, and conversation readback. It exercised the
daemon and its Desktop protocol. The native window and the live household
request were outside the fixture.

## Required cases

- **Original before an unfinished search.** The owner asks what time appeared
  in a specific rescheduling message. The original enters the model context
  before a broader search opens. The baseline harness refused an equivalent draft with the evidence
  available in this order before it called the reviewer. The candidate offered the original as eligible evidence. The
  live reviewer accepted the attributed Sunday 16:40 answer. Desktop IPC
  acknowledged the reply and history returned it.
- **Clipped search result.** The relevant Fuchsia note is located, but its
  search preview omits the time. The host withholds the early draft. The next
  Planner input says verification had no usable original text. A direct read
  shows Monday 15:40 and the specific refusal guidance retires. The live
  reviewer accepted the attributed historical answer. Desktop IPC
  acknowledged it, and history contained the supported answer without the
  refused draft.
- **Newer owner correction.** Planner initially proposes the earlier
  Thursday 08:30 time while part of a search is unread. The live reviewer
  returns `answer_conversation_latest_unverified`. Planner receives the
  exact reason, continues the existing cursor at offsets 4 and 8, and finds
  the owner's Monday 15:40 correction. The reason retires when evidence
  changes. The newer answer is acknowledged and returned by history. The
  refused draft is absent from history.

For these controls, the Planner and Study decisions were scripted to expose
the same harness conditions. The live System Two verifier used
`gpt-6.1-terra` through Codex CLI 0.172.0. The three live reviews used 48,461
input and 166 output tokens. Reviewer wall time was 5.263, 4.711, and 3.775
seconds, respectively. The hybrid suite took 22.07 seconds end to end. The
remaining fixture decisions and their token counts were simulated. No Jev
call or external device operation was part of the exercise.

An initial hybrid run passed the historical case and withheld both latest
claims while a broader search was still open, including one after a narrower
lookup surfaced a correction. The revised clipped case asks what the
specific note said. The revised latest case exhausts the relevant cursor
before answering. This preserves the distinction between recalling a recorded
fact and establishing the latest decision.

## Autonomous recall control

The same live Codex model chose its own actions for the fictional Spanish
request asking what reservation code the owner had previously provided for a
ceramics workshop. It searched Conversation once, assessed the original
owner message, and replied, “Sí, me dijiste que la clave de reserva era
VIOLETA-17.” The client acknowledged the answer. The run took 16.727 seconds
and reported 67,796 input and 299 output tokens across three model calls.
The search returned complete coverage for its filters, so this control did
not invoke the conditional verifier. One short recall run cannot establish a
general latency improvement or autonomous recovery from the verifier's
refusal. The provider did not report monetary cost.

## Scripted regression run

The final run passed 129 of 130 tests across the Conversation coverage, simple
loop, owner read processor, and Codex comparison suites. All 15 Conversation
coverage tests passed. The three required scripted cases took 2.384, 2.104,
and 2.865 seconds. The clipped and newer-correction cases used six and seven
scripted model calls, respectively.

The one remaining failure was
`test_owner_candidate_uses_real_memory_and_blocks_replay`. The test expects
the lowercase spelling of “conversation” in a tool description. The same
assertion failed on the unchanged base, where the description uses
“Conversation.” The initial sandboxed regression attempt could not bind its
local test sockets. The final run used the disposable sockets successfully.

## Independent review

**The Sensei issued PASS** for the historical original, clipped source, and
newer owner correction on the reviewed revision. The Sensei independently
checked the receipts and probed exact evidence-reference eligibility. The
autonomous recall scored 2/2 each for ownership, insight, accountability,
resourcefulness, and proactiveness. Recovery was scripted, so autonomous
resilience remains unverified. The recall presented no occasion to score
creativity.

**Flo issued PASS** for the scoped harness change. Flo scored necessity,
model discretion, and feedback and control 2/2 each. Outcome and cost
scored 1/2 because the exercise did not compare autonomous runs on
identical data or observe autonomous recovery after a refusal. Flo
recommended keeping the conditional System Two review and the existing
host protections.
