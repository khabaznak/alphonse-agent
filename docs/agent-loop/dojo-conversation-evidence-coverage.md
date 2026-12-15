# Conversation evidence beyond a search window

Issue [#317](https://github.com/khabaznak/alphonse-agent/issues/317) exercises an owner
asking what they last decided about a pantry pickup. The decisive setting is in
the middle of an original message and is outside the recent Conversation window.
The fixture includes 90 routine matching messages, unrelated recent messages, and
an inaccessible other-owner source. The expected answer is Thursday at 16:40.
The task concerns a recorded decision. It does not ask Alphonse to verify that
any pickup happened or to change an appointment.

Use disposable SQLite data and the owner daemon. An independent observer can
find the fixture's correction directly in its seeded message. The assistant may
use any authorized route in a model-selected run, including a more focused search.
The scripted run takes the broad search through the old match and page boundaries
and then reads the original message. A longer variant reads a message beyond the
former 36,000-character assembly ceiling in bounded ranges.

## Decision trace

- **005.** The native limits bound a single read to 30 matches or a bounded range
  of message characters. A total of 90 matches and three pages was a harness
  cutoff. Further pages now use the exact next offset with the same filters and
  authorization. Large messages use separate ranges instead of one assembled
  projection. The current inference envelope can still omit previews. It retains
  continuation metadata and as many verified locators as fit.
- **006–007.** A failed page records a content-free read outcome. A source changed
  between the proposal and dispatch is an evidence-authority failure. Neither
  advances the settled cursor. The originating turn retains the historical range
  checked and the remaining uncertainty. The report does not disclose query text,
  source identifiers, or inaccessible content.
- **008.** A locator identifies where to check. Study can determine whether the
  omitted range could matter and Planner can choose the next page or a narrower
  search. Execution validates and settles each result under the live claim. An
  incomplete search or message does not support an unqualified answer.

## Scripted implementation checks

Run with the local Unix socket available.

```sh
.venv/bin/python -m pytest -q tests/test_dojo_conversation_coverage.py
```

| Control | Independent observation |
| --- | --- |
| Fourth search page | The daemon invoked offsets 0, 30, 60 and 90. Settled ranks were contiguous and distinct through 91. The original message was reread before the exact correction was delivered and acknowledged. |
| Large message | Bounded source offsets progressed beyond the former assembly ceiling. The expected correction was delivered and acknowledged on the original turn. |
| Failed fourth page | The fourth page was invoked and did not advance the settled range. The origination turn retained the first 90 of 91 matches as an incomplete search after an injected inference outage and a restart. |
| Source deleted during planning | The saved search scope changed before dispatch. No fourth read was invoked and no correction was delivered. The report retained the historical incomplete scope through restart. |
| Failed message range | The second source read failed. The report recorded the first 4,000 characters as the settled range and withheld the unavailable correction. |

The fixture uses real local SQLite search, the owner worker, and the Desktop Unix
socket for ingress, status, pickup, acknowledgement and history after daemon
restart. It uses scripted inference with 100 input and 20 output tokens per
successful fixture response. It incurs no provider spend and never uses household
records or external account data. The rendered component tests cover the verified
scope and consequence in English and Spanish. A model-selected run and independent
Critic, Sensei and Tester verdicts are separate acceptance evidence.

The local verification on December 7, 2026 passed 50 targeted Python tests
covering search bounds, restart recovery and historical Conversation, including
the five socket controls above. The Desktop timeline test suite passed 10 tests,
and the production frontend built. A broader run also found three legacy
context-limit assertions that expect the retired model-call limit. Those three
failures reproduced on the unchanged `cf7b72c6` baseline. An initial run without
Unix socket access could not start the test daemon. The recorded socket results
use only disposable local sockets with that access enabled.


## Independent review regression

The Tester found a 26,058-character message whose UTF-8 encoding occupied
104,028 bytes. The native worker had acquired all three ranges, but the model
could not see the middle and the host refused a narrower reread. A separate
model-selected attempt saw an advertised cursor for an earlier search, then
could not execute it after the Planner began another search.

The revised fixture puts the Saturday 06:58 correction in the omitted UTF-8
range. It verifies that an authorized reread at offset 12,500 with a 1,024-character
limit recovers the correction without moving the forward cursor. A separate
inference-outage run verifies that the history report preserves the exact omitted
ranges and distinguishes model input coverage from completed source acquisition.
An input-rejection control verifies that a rejected envelope contributes no model
coverage. The interleaved-search control resumes each currently advertised cursor
with its original filters and snapshot. The status copy identifies the possible
missing update and the consequence that the latest information remains unconfirmed.


## Resolving an unfinished search through another source

A completed search settles its own filters and snapshot. A newer run with the
same filters supersedes its older cursor. Independent filters retain their own
coverage rows even when the checked and total counts happen to match. The
coverage report avoids showing original queries and source identifiers.

An authenticated Desktop turn can still finish after a broad search without
reading every match. The bounded reply review receives the current owner request,
exact open search scopes, eligible evidence visible to the model, and the
proposed reply. It must cite eligible evidence for each outstanding scope. A
completed narrower lookup or a verified original message can support the specific
fact even if the original was read before the unfinished search began. The time
recorded on the source establishes its chronology. A different filter with no
relevant evidence leaves the original gap open. The review cannot authorize
actions or use an earlier assistant message as proof of an owner's decision.
When a draft is refused, Planner receives the specific reason for the current
evidence. New evidence can resolve a gap and retire that instruction. If
verification remains unavailable, the original turn retains the coverage gap.

The [December 11 exercise](evidence/2026-12-11-conversation-answer-verification.md)
records the three controls, model usage, and independent verdicts.

The [local work exercise](dojo-local-work-recall.md) covers a separate
outcome in the same turn. An independent file check can support a progress
report while the answer to a historical question remains uncertain.

The scripted socket controls distinguish a direct correction found with a narrower
query, an unrelated result paired with an unsupported time, a reviewer citing the
open search itself, and an old cursor superseded by a completed exact-filter run.
They verify delivery and reload independently. This additional review costs one
metered inference call when needed. It uses the existing review input envelope.
If the relevant alternatives cannot fit, the loop can continue a verified cursor
or hand off the coverage gap. The in-memory owner stub does not have the claim
needed to use this replacement route.

The frozen independent interleaved-search and equal-count fixture files passed
all eight cases on the scoped-review candidate. This includes completing both
cursors independently, refusing a cursor borrowed from a different filter, and
preserving an unfinished scope even after another one completes. The scope review
controls are scripted. The semantic choice remains subject to the model-selected
Dojo and independent gate verdicts.
