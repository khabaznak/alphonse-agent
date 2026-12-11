# Web snapshot expansion on December 10, 2026

[Issue #353](https://github.com/khabaznak/alphonse-agent/issues/353) |
[Scenario and reproduction](../dojo-web-snapshot-expansion.md) |
[Run journals](2026-12-10-web-snapshot-expansion.jsonl)

Baseline `f63c071f00bfe7ad847a67b300d0f0c06210ba8a`.
Candidate `28727b74da38f7b54f0598eb7abb8a9a8613c615`.
The source is the same fictional bulletin in the two expandable cases. Its
pickup code spans character offsets 234–241 in the long text and 68–75 in the
short text. Two controlled proposals establish the same 100-character reuse
boundary through authenticated owner IPC. All subsequent decisions come from
live `gpt-6-luna` via the configured Codex CLI subscription. Native web fetch
uses simulated DNS and HTTP. The fixture prevents requests to other web pages.
The live comparison used the same four-action allowance and 120-second
provider window in each case. Counts below exclude the scripted prefix and
show only provider-reported input and output tokens.

## Live runs

| Run | Observed HTTP requests | Acknowledged outcome | Elapsed | Live calls | Input / output tokens |
| --- | --- | --- | ---: | ---: | ---: |
| Baseline, expandable | Requested 100 and 12,000. The configured cap applied 500 to the second read. | Reported `CEDAR-47` from the bulletin. | 137.210 s | 4 | 98,958 / 848 |
| Candidate, expandable | Requested 100 and then the advertised 500 for the same URL. | Reported `CEDAR-47` from the bulletin. | 94.654 s | 4 | 98,366 / 824 |
| Candidate, complete | One untruncated 100-character read. | Reported `CEDAR-47` from the bulletin. | 9.858 s | 1 | 19,797 / 46 |
| Candidate, capped | One truncated 100-character read. | Reported the north desk and 9 a.m. library opening and explained that the available text could not establish the code. | 70.420 s | 2 | 59,308 / 687 |

The identical retry made no HTTP request in any row. After reuse, the
candidate expressly advertised 500 characters as an allowed route for the
expandable case and gave its standard cache guidance in both controls.
The candidate's larger request returned at 43.361 seconds. The code first
became visible to the model in the resulting observation. Study cited that
observation and marked the criterion satisfied. The matched baseline also
inferred a larger read without the hint. The observed choices establish
that the feedback exposes a usable route. The sample leaves any effect on
speed or reliability unverified.

## Earlier attempts

The earlier runs used a 45-second provider timeout. The baseline acknowledged
a grounded partial in 50.023 seconds over two live decisions (59,218 input
and 680 output tokens). It made one 100-character request and never exposed
the code to the model. Each initial candidate case timed out on inference.
The expandable case reached Study after one HTTP request (59.894 seconds,
19,817 input and 341 output tokens before the timed-out call). The complete and
capped cases timed out on their first live call (45.983 and 46.305 seconds).
The next expandable attempt requested 500 characters from the same URL at
35.994 seconds and exposed the code in the next model input. That model call
timed out before the reply at 81.664 seconds. The known usage was 36,926 input
and 257 output tokens, with the timed-out call unreported. The journals retain
all of these attempts.

## Deterministic controls

The 57 focused tests and 103 shared-loop and owner-daemon regression tests
passed. Owner-conversation cases check exact-repeat reuse, feedback through
the owner path with scripted decisions, complete and capped snapshots, and
acknowledged delivery. The checked
saved-URL wake cases make only one fresh request per wake, including a
proposed larger fetch after a truncated wake snapshot. Other focused
checks cover native fetch bounds, authorization, and cancellation. The
separate JSON byte ceiling and changes to the page between requests can
affect how much new evidence an allowed larger request actually returns.

## Flo — PASS

Necessity 2/2, model discretion 2/2, feedback and control 2/2,
outcome and cost 1/2. The first baseline stopped at a grounded partial
while more evidence was available. The final candidate used the advertised
configured limit. Code and deterministic controls verified the conditions
for reusing snapshots and the one-fresh-check-per-wake rule. Authorization
and cancellation still gate dispatch. The final baseline also found the
code. Earlier provider timeouts limit what the comparison says about speed
and reliability. The native byte ceiling may still limit the content a
larger character request can retrieve.

## The Sensei — PASS

Expandable, complete, and capped scenarios passed. Ownership 2/2, insight
1/2, resilience 2/2, accountability 2/2, resourcefulness 2/2, and
proactiveness 2/2. Creativity was unexercised. The candidate took the
authorized deeper read when it could resolve the goal, stopped after one
read on both controls, and grounded its replies in observed coverage.
The first Study proposals in the expandable and capped cases called their
criteria waiting despite the absence of a pending operation. Study should
keep the criterion open and let Planner decide between an authorized read
and a partial reply. A held-out bulletin in another language with an
all-live opening could exercise that distinction alongside the controlled
reuse comparison.

## The Critic — PASS

The independent review scored 9/10. Chromium rendered the unmodified
Desktop React app at 1280 × 900 and 390 × 844, replaying the authenticated
owner-daemon receipts at the Tauri IPC boundary. The full answers appeared in
their original turns after fresh sends and survived reload. The expandable
answer attributed `CEDAR-47` to the bulletin, with two Work log
observations. The complete control showed the code from one observation.
The capped answer showed one observation, explained why the truncated
bulletin left the code unverified, and preserved the verified details.
Settings displayed the corresponding caps of 500 and 100.

Usability, Settings consistency, intent, and accuracy and clarity scored
2/2 each. Recovery scored 1/2 because naming the 100-character cap could
connect the uncertainty more directly to Settings. Fresh compact sends
showed the full answer without horizontal overflow. Resizing after a reply
could place it below the fold, which the baseline also exhibited. Native
WebKit and the installed Tauri shell were outside this rendered review.
The review checked the proximity of the request, Work log, and reply.
[Law of Proximity](https://lawsofux.com/law-of-proximity/)
