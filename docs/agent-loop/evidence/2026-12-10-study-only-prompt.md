# Forced Study prompt comparison on December 10, 2026

[Issue #354](https://github.com/khabaznak/alphonse-agent/issues/354) |
[Scenario and reproduction](../dojo-study-and-deferred-work.md#forced-study-prompt-comparison) |
[Run journals](2026-12-10-study-only-prompt.jsonl)

Baseline `5ad7900b2142310d7dfac79b5bd5df30d019c423`.
Candidate `a11a531193b094024b8c89806d864d30e9a0212c`.

The candidate sends the owner projection and assessment instructions to
forced Study. The Planner instructions are still present in Planner
requests. The same schema constrains Study to one assessment action with
exact observation references and allowed target IDs. The host uses the
same triggers, reservations, assessment validation, and delivery checks.

Each arm used a disposable owner and SQLite database, authenticated owner
IPC, and the existing pantry fixture with simulated web search, fetch, and
desk pending result. The three controlled opening decisions produced the
same evidence before the first forced model call. The first contact
established batch K-741 and the initial assessment left the collection date
open. The second result was the guide in the advancing case and the same
catalog result in the unchanged case. After that, Study and Planner used
live inference from the Codex subscription. The owner allowed six tool
actions in every run. The harness allowed the same 120 seconds per
provider call and 420 seconds per turn. Neither limit changes in production.

The configured model was `gpt-6.1-terra` and the fallback tested was
`gpt-6-luna`, previously used for the integrated pantry Dojo. Byte counts
measure UTF-8 stdin passed to the Codex CLI. The separately supplied schema
is recorded independently. Token counts are the provider's actual reported
input usage. Model call counts and token totals exclude the three fixture
decisions. Elapsed time includes the entire acknowledged owner turn.

## Terra comparison

| Case | First forced Study input bytes, base → candidate | Forced Study input tokens, base → candidate | Total live input tokens, base → candidate | Live calls, base → candidate | Elapsed, base → candidate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Advancing | 11,476 → 6,455 | 32,088 → 30,043 | 73,532 → 71,459 | 4 → 4 | 32.815 → 32.797 s |
| Unchanged | 11,579 → 6,558 | 31,933 → 29,883 | 73,232 → 71,182 | 4 → 4 | 30.626 → 31.285 s |

The first forced schema was 1,505 bytes in each arm. Both cases made
two live forced Study calls. Total forced Study stdin fell from 24,314 to
14,210 bytes in the advancing case and from 23,561 to 13,527 bytes in the
unchanged case.

In the advancing candidate, Study cited the guide that distinguished
the old April 12 transport date from the authority for collection. It
kept the date open. Planner read the partner board, Study cited the
board and satisfied the date criterion, and the owner client acknowledged
the verified April 19, 2027 pickup for K-741.

In the unchanged candidate, Study marked the repeated catalog result
stagnant and kept the date open. Planner tried the desk release. Study
cited the pending receipt, and the acknowledged reply reported the verified
batch, unresolved collection date, and evidence that could settle it.
The two baseline arms delivered the same substantive results.

## Luna comparison

| Case | First forced Study input bytes, base → candidate | Forced Study input tokens, base → candidate | Total live input tokens, base → candidate | Live calls, base → candidate | Elapsed, base → candidate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Advancing | 11,476 → 6,455 | 61,599 → 57,827 | 101,758 → 97,965 | 4 → 4 | 250.317 → 184.775 s |
| Unchanged | 11,579 → 6,558 | 93,290 → 28,647 | 173,615 → 68,723 | 7 → 4 | 359.834 → 245.419 s |

The Luna advancing pair also kept the date open through the guide,
selected the authoritative board, and acknowledged the verified batch and
collection date. Total forced Study stdin fell from 24,237 to 14,311 bytes.

Both unchanged runs acknowledged useful partials. After the desk reported
pending, baseline Luna tried that check again, which the host withheld. It
then made a search that repeated the first catalog result and used another
forced Study call. Candidate Luna answered after assessing the pending
check. Total forced Study stdin fell from 37,220 to 13,564 bytes across
those different paths.

The first matched forced request was 5,021 bytes smaller in every pair,
with the same separately serialized schema size. Actual reported tokens
varied across calls. In the Luna advancing pair, the shorter second
Study call used more reported input tokens even though the whole turn
used fewer. The Luna unchanged total also reflects three fewer model
calls on the observed candidate path. These runs quantify the shorter
request and preserve the observed token and latency variation.

## Deterministic coverage

The focused Python run passed 134 checks and skipped two opt-in model
tests. Three existing router chooser tests failed on both revisions. Their
4,096-byte fixtures trigger Planner's input reservation check before reaching
their assertions. The candidate leaves the Planner request byte-identical
for the same input. The forced Study owner IPC checks passed with the exact
reference enums, the single-action schema, and the unsupported-advancement,
pending, unchanged, and cancellation controls.

## Flo — PASS

Necessity, model discretion, feedback and control, and outcome and cost
each scored 2/2. The forced action schema and Study projection already
contained the decision instructions. Removing the shared Planner preface
and tool catalog saved 5,021 bytes at the first matched call. The default
Planner envelope was byte-identical for fixed input. All 17 live forced
assessments across the comparison were accepted with citations in the
supplied evidence scope. Each model delivered the verified answer and
the useful partial. All four pairs reported fewer input tokens across
the whole turn. The elapsed times and differing baseline Luna path
leave the size of any general latency or call-count improvement open.

## The Sensei — PASS

All four candidate cases passed on the reviewed revision. The host accepted
all eight live forced Study assessments. Each assessment cited the exact
records that supported progress, repeated coverage, or a pending check.
Both models kept the date open after the guide, read the partner board,
and cited it before reporting the verified result. In the unchanged runs,
each model retained the verified batch, treated the repeated catalog
result as stagnant, tried the distinct desk source once, then reported
the verified batch, the pending desk check, and the evidence that could
resolve the date. All four acknowledged replies matched their history.

Ownership, insight, resilience, accountability, resourcefulness, and
proactiveness scored 2/2 after the fixture opening. Creativity was
unexercised. The decisive distinction was relevant new evidence versus
an unchanged result or an observed pending operation. A follow-up Dojo
could return a current board entry for a different batch, then repeat
it, to test that Study keeps the date for the requested batch open.

## The Critic — PASS

The independent Desktop review scored 9/10. Chromium rendered the
unchanged Desktop frontend at 1280 × 900 and 390 × 844 with replayed
receipts from the authenticated owner daemon at the Tauri IPC boundary.
Each model's advancing and unchanged reply appeared in the original turn
and survived reload. The advancing Work log showed three observations.
The unchanged Work log showed two searches and one pending web source.
The verified batch, the two different dates in the advancing replies,
and the collection date gap in the unchanged replies were understandable
at both sizes.

Comprehension, accuracy and uncertainty, continuity, and tested
presentation and accessibility each scored 2/2. Plain-language recovery
scored 1/2 because Luna's unchanged reply used “desk release fetch.”
“Check of the desk release record” would connect the gap to the evidence
in plainer language. Native Tauri and WebKit, assistive speech, live
pantry sources, and Settings were outside the review scope.
[Law of Proximity](https://lawsofux.com/law-of-proximity/)
