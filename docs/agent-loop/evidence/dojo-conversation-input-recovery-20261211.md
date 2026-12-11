# Conversation input recovery, December 11, 2026

This Dojo evaluates [issue #363](https://github.com/khabaznak/alphonse-agent/issues/363)
on candidate `bb5d4f8f`, based on `e0feb6bb`. The reported household run
stopped after about 86 seconds, six model calls, three searches and one
original-message read. Search returned relevant locators. The read did not
contain the requested fact, Study produced no usable assessment, and the next
request exceeded local preflight before a draft reached verification. The
provider reported 176,627 input tokens and 884 output tokens.

## Owner IPC and exact preflight

[The scripted controls](../../../tests/test_dojo_conversation_overflow.py)
use the normal daemon and owner Desktop Unix IPC with temporary persistence,
the default tool registry, fictional messages, and a scripted provider. The
paired history has an original owner record, a misleading assistant recap,
a newer owner correction, overlapping searches, and a rejected Study
assessment. Each run expands the general tool catalog with inert text to
force a real serialized input rejection. The paired runs with recovery
disabled use the same candidate, history, and stress injection.

The first historical refusal measured 108,082 envelope bytes. The input
consisted of 9,723 context bytes,
8,770 chooser instructions and 87,123 catalog bytes. The 452-byte output
schema travels separately from the envelope. JSON framing and escaping are
included in the envelope check. The diagnostic records sizes without
including message contents, queries, or private identifiers. The local
ceiling remained 65,536 bytes, and no elapsed deadline was enabled.

| Scripted path | Elapsed | Searches | Original reads | Model calls | Outcome |
| --- | ---: | ---: | ---: | ---: | --- |
| Historical, recovery disabled | 1.782 s | 2 | 0 | 3 | Local input preflight stopped the turn. |
| Latest, recovery disabled | 1.732 s | 2 | 0 | 3 | Local input preflight stopped the turn. |
| Historical | 4.332 s | 2 | 1 | 6 | Opened the original, passed scope review, and delivered the attributed fact. |
| Historical, owner allows three actions | 3.472 s | 2 | 1 | 6 | Planner saw one action remaining before reading and zero before answering. |
| Latest | 10.102 s | 4 | 2 | 9 | Followed useful pages at offsets 4 and 8 and verified the newer owner correction. |
| Source withdrawn | 2.463 s | 2 | 0 | 5 | The old locator disappeared and the reply qualified what remained unverified. |
| Cancelled before dispatch | 1.909 s | 2 | 0 | 4 | No original-message read and no draft. |
| Spanish no-fit | 2.363 s | 2 | 0 | 3 | Returned a Spanish partial report on the original turn. |

The historical and latest scripted runs reported simulated counts of 780
input and 150 output tokens, and 1,170 input and 225 output tokens. The
cancellation ledger conservatively charged the unsettled reservation.
The UTF-8 control retrieved a 104,039-byte original in three raw reads and
reopened only characters 12,500–13,524 when its middle was clipped. A
separate completed-search control showed that even a fully acquired search
can have only locators in the model's view. The proposed guess was rejected,
Planner received the original-text reason, and only the grounded answer was
delivered.

The final Python command passed 36 tests, including all 10 issue controls,
and skipped two opt-in Study model exercises. An independent source-boundary
run passed 22 more tests. Five failures in wider owner and chooser checks
also occurred on the unchanged `e0feb6bb` baseline.

## Live focused decisions and scope review

The two live runs use the same fictional history and three scripted prefix
decisions to guarantee the same discovery and Study rejection. OpenAI Codex
with GPT-6.1 Terra then selects the focused actions and performs the
conversation-scope review. Provider-reported tokens below cover the live
calls only. The client acknowledged both drafts.

| Live result | Elapsed | Searches after prefix | Original reads | Live calls | Provider input / output tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Historical | 20.374 s | 0 | 1 | 3 | 52,997 / 248 |
| Latest | 117.698 s | 3 | 9 | 14 | 282,913 / 1,154 |

The historical reply attributed the fictional address to the old record in
Spanish. The latest reply reported the newer value and explained that the
correction did not explicitly name the workshop and that the current
address was unconfirmed. The conversation-scope verifier supported both
replies. Focused Planner envelopes ranged from 19,618 to 21,600 bytes for
historical and 19,573 to 38,149 bytes for latest. Their oversized ordinary
preflights ranged from 108,111 to 111,694 bytes and from 108,066 to
128,297 bytes, respectively.

These runs measure the configured provider and synthetic history. They
demonstrate recovery and evidence handling without establishing a general
latency improvement, visibility into provider-side work, or reproduction
against a household account. The latest request can require more work than
a dated historical recall. The local admission check applies to input
bytes, while the provider reports its own token usage.

## Desktop

The production React App fixture runs with synthetic IPC in Chromium at
1280 × 900 and 390 × 844. The interface is English and the Spanish failure
remains under the original request, above a later unrelated request.
The reply describes earlier matches and unreviewed message text. The
numeric coverage is initially folded into Work Log. Keyboard focus stays
on that disclosure when it opens and closes. The successful fixture
attributes the recalled address to the prior conversation. The fixture
offers no continuation because no action carries scoped evidence forward.
The full Desktop suite passed 505 tests and the production build completed.

## Independent gates

- **The Sensei — PASS on `bb5d4f8f`.** Independently reran all 10 owner IPC
  controls in 39.59 seconds and reviewed both live receipts. Ownership,
  insight, resilience, accountability, and proactiveness each scored 2/2.
  Resourcefulness scored 1/2 given the additional latest reads. Creativity as
  a model trait was unverified. The device identity and current-state
  qualifications matched the observed evidence.
- **The Critic — PASS on the Desktop changes in `bb5d4f8f`.** Independently
  checked the rendered failure and attributed success at both viewport
  sizes. Rendered usability, understanding, response quality, and recovery
  guidance each scored 2/2. Work Log was usable by keyboard, and the layout
  fit at both sizes. Settings integration and native Tauri were outside the
  browser exercise.
- **Flo — PASS on `bb5d4f8f`.** Independently reran all 10 owner IPC
  controls in 36.86 seconds and confirmed the matched baseline, unchanged
  admission check, existing authorization and budget fences, and model
  discretion to read a source or follow useful pages and ranges. Necessity,
  discretion, and feedback and control each scored 2/2. Outcome and cost
  scored 1/2. The latest live result still took nine reads and three
  follow-on searches.

The scope review checks each open search against visible evidence. For
closed searches, the locator-only check establishes that usable text is
present. A completed search with no original read and no remaining open
window can have no quantitative coverage row if the bounded fallback
report also cannot run. The Spanish open-search and clipped-message
fallbacks were exercised here.
