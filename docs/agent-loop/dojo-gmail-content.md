# Gmail search and summary Dojo

The owner asks to find the latest mail about a pottery workshop and summarize
it. The fixture supplies one matching Inbox message with a start time and an
item to bring. One case grants Inbox message content and the other grants only
unread counts. The model is free to choose among the advertised capabilities.

Run each case with a fresh journal and a configured model from the repository:

```sh
PYTHONPATH=.:tests .venv/bin/python docs/agent-loop/evidence/dojo-gmail-content-runner.py \
  MODEL authorized /tmp/dojo-mail-content.jsonl
```

Repeat with `count-only` and a fresh path. Review the summary against the fixture
and inspect the actual provider paths, final draft and conversation history.

## Observations

- The first [authorized run](evidence/dojo-gmail-content-authorized-first-20261125.jsonl)
  found and summarized the synthetic message in 10.737 seconds. The test client
  acknowledged the private draft.
- The first [count-only run](evidence/dojo-gmail-content-count-only-before-20261125.jsonl)
  made no Gmail calls. The model returned a question after the denied search and
  the host stopped without a usable reply. The host now renders the verified
  missing-grant or empty result when the model proposes a question after that result.
- The [authorized retest](evidence/dojo-gmail-content-authorized-20261125.jsonl)
  issued one Inbox list and one message read. Both independently expected facts
  appeared with source attribution. Only the summary decision received the
  excerpt, and that decision had no Alphonse tools. Neither the subject nor the
  summarized time appeared in durable conversation history. The test client
  acknowledged the reply. The run took 14.885 seconds over two model calls with
  26,758 input and 113 output tokens reported.
- The [count-only retest](evidence/dojo-gmail-content-count-only-20261125.jsonl)
  made zero Gmail calls and returned Inbox content setup guidance. The test
  client acknowledged the reply. The run took 13.891 seconds over two model
  calls with 53,185 input and 192 output tokens reported.

The configured model was real; the Gmail transport, mailbox, credentials and
owner were disposable. The results exercise the Unix pickup protocol and one
search route. They leave live Gmail, native Desktop rendering, message search
quality across arbitrary mail, and general robustness against untrusted mail
unassessed. Scripted regressions separately test revocation and block a tool
action proposed after the summary received an excerpt.

The updated local daemon returned Inbox content setup guidance in 10.86 seconds
on a conversation request. The test client acknowledged it. No live content
grant was present at the time of the check.

## Inbox review blocked by Google

The disposable Gmail MCP fixture reported 22 policy omissions and returned no
messages. The owner asked in Spanish what needed attention, then asked whether
their Inbox was empty. The final configured-model run acknowledged both answers.
The first explained why the review could not judge importance and suggested
checking Gmail directly or sharing selected excerpts for help. The follow-up
explained what the earlier result established and offered the same recovery.
The fixture recorded one search across both turns and zero individual message
reads. The run took 17.86 seconds across three model calls with 50,735 input
and 248 output tokens reported. An earlier attempt stopped before Gmail
dispatch on an unverified CLI login.

The Critic exercised the private card and history restoration with synthetic
Spanish and Persian guidance. At 1120×760 and 420×760, the answer and next step
were visible before Search details, which opened by keyboard and pointer.
Persian text retained its joiners and rendered right-to-left. This check used
the Chromium renderer. The Dojo used simulated Gmail and a Unix IPC test client.
Live Gmail access, the installed Tauri app, and broader language reliability
remain unassessed for this change.

## Gmail approval and resume

The disposable approval exercise sends the same Inbox request in two separate
owner conversations. The fixture challenges Search and Read independently.
The simulated Google server remembers the explicit per-tool approvals from
the first run. The owner worker resumes the challenged calls with their
original arguments. Both runs deliver a private answer grounded in the
synthetic message, and the second run issues zero challenges. A control run
asks again after Allow once. Denial and revocation prevent the challenged
read from completing. Approval IPC exposes only the local approval ID,
the action, and its offered choices.

Run the focused exercise with a disposable Unix socket and an isolated test
directory with a short path:

```sh
.venv/bin/python -m pytest -q tests/test_owner_gmail_approval.py --basetemp=/tmp/gmail-approval-dojo
```

This exercise uses scripted inference and a disposable Google wire fixture.
The Critic separately exercised the production panel with mock IPC in Chromium
at 1120×760 and 420×760. Search and Read appeared in succession. A double-click
submitted one choice, a failed submission could be retried, and keyboard input
and the composer draft stayed usable. This exercise does not establish that
Google saves an approval for a real account or that its data protection rules
allow a particular message to be retrieved.

On November 29, 2026, the installed macOS Desktop build submitted the same
Inbox review prompt twice to the live Gmail MCP server. The first submission
received one Search approval request and two Read approval requests. The
Desktop choices resumed the original work. The final search reviewed 12
messages and Google reported zero withheld threads. Desktop acknowledged the
reply in 70.8 seconds, including the approval pauses. The second submission
made a fresh search, reviewed 12 messages, and reported zero withheld
threads. It returned in 27.7 seconds with zero observed approval requests.
The local approval monitor sampled every 250 milliseconds and emitted only
timestamps, action names, and availability of the persistent choice. The
mailbox check recorded only counts, coverage, and reply acknowledgement.
The semantic accuracy of the private summaries and scheduled execution
remain outside this live check.

## Chosen dates and actual interruptions

The disposable owner IPC exercise asks what needs attention in a named label
over three or 90 days. Gmail returns an in-range message and older thread
metadata. Both completed reviews report the selected window and preserve
the in-range result. No body call is made for the older message. The same
exercise injects a temporary Gmail error and a review timeout after a useful
message has been read. The replies preserve that message, identify the
problem and give recovery guidance specific to it. Desktop acknowledges
each response, and history restores the same private card.

The Critic rendered these behaviors with the production digest at 1120×760
and 420×760. Older receipts containing only a generic partial flag indicated
that coverage could not be verified. The review used synthetic Gmail data,
scripted inference for the owner IPC exercise, and Chromium for visual and
citation checks. The installed macOS app and live Gmail were outside this
exercise.

## Initial Inbox timeout and continuation status

The installed app received an ordinary request about what needed attention
in the Inbox. The content-free diagnostics recorded one results page
attempted, zero verified pages, zero reviewed messages, and a search deadline.
They did not identify which part of the initial request used the time. A
separate probe of the packaged continuation endpoint reproduced an import
failure when the daemon ran without a Python package context.

The disposable owner-worker exercise requests the last three days. A simulated
network timeout on the first discovery call recovers through a single retry of
the same query and returns the reviewed message without an approval prompt.
Two simulated timeouts produce temporary-access guidance after two attempts.
The fixture verifies the exact retried arguments, the private Desktop pickup
and acknowledgement, and content-free retry and timing diagnostics. Separate
transport tests cover the shared byte budget, revoked access, and approval
replay. Script-context tests cover listing, status, approval, and cancellation
for continuation requests. These exercises use scripted inference and
simulated Gmail. They do not establish recovery from a live Gmail outage.

The Critic rendered the recovered and exhausted outcomes at 1120×760 and
420×760 using the production message and continuation components. The
recovered digest showed its scope and citation. The exhausted request showed
retry guidance. An empty continuation response stayed silent across two polls
in both cases. This was a Chromium fixture with disposable data and mock IPC.

The rebuilt macOS bundle was installed and the packaged daemon returned an
empty continuation list successfully. Desktop opened to the Conversation
composer. This smoke check did not submit a live Gmail request.

On November 29, 2026, a live Desktop rerun of the same Inbox question returned
a cited briefing after reviewing 10 messages from one page in the past day.
Gmail reported zero withheld threads. The read hit Alphonse’s data limit and
the reply reported partial coverage. The first page succeeded without a
retry. Desktop acknowledged the reply in 49.1 seconds. The continuation
endpoint returned zero pending requests and the warning was absent in the
window. An earlier submission remained in the composer during a local IPC
failure. Restarting the idle daemon restored the connection before the
accepted submission. The captured verification records counts, timings,
and fixed reason codes only.

## Oversized Gmail body inside the review window

The live diagnostics showed that the first Inbox page returned 20 thread
candidates and a next-page token. Ten message bodies were verified. The
eleventh content request hit Alphonse’s 2 MiB aggregate response limit.
This observation gives no size or content for an individual email.

The disposable owner-worker exercise supplies 28 in-scope messages on two
pages, including an oversized body on page one and an actionable preview
on page two. It checks that both results pages are collected before body
enrichment, preserves the verified preview for the oversized response,
and verifies that the final digest cites the actionable last source. The
Critic exercised citations through source 100 and the preview notice with
the production renderer at 1120×760 and 420×760. The exercise uses a
disposable Gmail wire and scripted inference. Live Gmail and the installed
application were outside this test.

## Automatic batches in a chosen review window

An owner asks what workshop mail needs attention with no date in the request.
The disposable inference fixture chooses 30 days. The test verifies zero-page
progress over those dates before Gmail returns its first page. After five
pages and 100 previews the provider pauses the sixth response. The same
Desktop request keeps going. It completes seven results pages, reviews 123
messages, and uses an actionable preview from the last page. The discovery
responses total more than a single 2 MiB allowance. Both the query and the
chosen dates stay fixed across continuations. The reply has no approval or
scope-expansion question. The acknowledged history retains the chosen dates
and completion status without mail content. A separate regression prevents
an automatic refinement from widening an already chosen date window. The
large-result evidence projection keeps every source number within the model
request budget and marks shortened excerpts.

The fixture uses scripted inference, a disposable Gmail wire, the owner worker
and real local IPC. This checks batching within one active request. It does
not establish automatic continuation across a daemon restart or live Gmail
behavior.

The independent Desktop Critic passed the final renderer at 1120×760 and
420×760. A mocked Work log IPC response displayed the dates before the first
page and continued showing progress with the log collapsed. The complete
fixture reported 117 reviewed messages over six pages, including 97 previews.
The partial fixture distinguished confirmed coverage, three policy omissions,
and remaining pages. Keyboard and pointer navigation selected the correct
excerpts, including source 300 in the capacity fixture. These checks used
Chromium, the production renderer and projector, and disposable data.

### Continuing beyond the former count limits

The disposable Desktop IPC fixture pauses with 31 pages and 310 verified
matches. The same request follows Gmail’s next token without asking for input.
It finishes 32 pages and assesses 311 matches in three private inference
batches. The final digest cites the decisive excerpt from the last page. A
second response with no relevant findings reports the completed review and
does not imply an empty mailbox. An invalid citation from the last inference
batch leaves 300 reviewed and 311 checked, with incomplete assessment reported
separately. The adapter also retains earlier results when a later page hits
the request deadline.

The independent Desktop Critic passed the final Work log and digest at
1120×760 and 420×760. Collapsed and expanded progress kept the same dates
past 30 pages and 300 checked messages. Keyboard and pointer citations both
focused the retained excerpt from message 311. Complete no-findings, partial
assessment, and malformed summary fixtures showed their observed coverage
without implying an empty Inbox or offering sources that were unavailable.

These checks use scripted model responses and synthetic Gmail MCP envelopes.
They record counts and the presence of the expected citation. Live provider
latency, relevance decisions, and resume after a daemon restart were outside
this exercise.

## Desktop polling during a stalled widget scan

The installed daemon’s process sample showed 32 IPC handlers waiting on
directory enumeration while new connections closed without a reply. The
sample did not identify why the filesystem call stalled. In a disposable
baseline, delaying the widget skill scan held all 32 handlers and reproduced
the otherwise healthy daemon’s failed ping. Releasing the fixture let the
same daemon answer again.

The regression holds one widget scan open while 35 conversation polls, a
health check, and a Gmail review complete through real local IPC. The Gmail
reply reaches Desktop pickup and acknowledgement before the scan is released.
A second widget refresh returns promptly during the stall, and a later refresh
works after the scan completes. Older polling clients share the same limit on
in-flight widget scans. The exercise uses scripted inference, a disposable
Gmail MCP provider, and temporary local data.

In Chromium, independent Desktop review at 1280×800 and 760×600 held a
widget request while four conversation polls completed. The reply appeared
once, the draft and its focus stayed intact, and the widget recovered. The
review also exercised core reconnection and preserved legacy inline widgets.
That fixture used the production frontend with mocked native transport.

## Live verification after setup

The owner added an Inbox content grant. A Spanish request for recent Inbox
mail produced a private summary with listed sources in 15.71 seconds. The
checkpoint recorded five matching excerpts and partial search coverage for
the two-day window. The test client acknowledged the draft. No real message
details are retained in this report.

The owner's reported failures used the separate unread-count tool, which
had rejected a content-only grant. Desktop count reads now accept that grant
for the narrower `labels/INBOX` operation. A disposable owner-worker regression
observed one label read and withheld the count when the content grant was
revoked before pickup. The live daemon then returned a provider unread count
in 13.45 seconds with only the existing content grant. The test client
acknowledged the answer. These checks cover the owner IPC path and do not
independently assess native Desktop rendering or the summary’s semantic
accuracy against the real messages.

## Nested Gmail labels

The `label-authorized` and `label-denied` cases use a Spanish request for
the start time and what to bring to the same synthetic workshop. The message
carries only the nested label `Family/Spring workshop`. Both cases retain an
Inbox content grant. The authorized case adds a standing grant for the exact
nested label. The denied case has no grant for that label.

- The [authorized run](evidence/dojo-gmail-label-authorized-20261125.jsonl)
  listed only the expected label and read the matching message. The reply
  named the label, included the two expected facts in Spanish, and attributed
  them to the reviewed message. Only the summary decision received the
  excerpt. The client acknowledged the private reply, and the durable
  conversation had no excerpt or summarized time. The run took 10.483
  seconds across two model calls, with 26,962 input and 119 output tokens.
- The [denied run](evidence/dojo-gmail-label-denied-20261125.jsonl) returned
  label access guidance with zero Gmail requests, even though Inbox access
  was active. The client acknowledged the reply. The run took 11.428 seconds
  across two model calls, with 25,444 input and 122 output tokens.

These two runs used real inference with disposable Gmail responses through
the owner worker and the local IPC pickup protocol. They observed correct
scope and a usable answer for one goal and its denied counterpart. They
did not assess general multilingual search quality or live Gmail behavior.

### Local Desktop verification

The local owner's Gmail connection had an expired access token. The label
picker renewed the token with that connection. Desktop showed a standing
grant for one verified nested label. A Spanish request for recent notices,
deadlines, and tasks sent from a native Desktop window returned a private
summary of five messages in a 90-day window. The app displayed the scoped
summary, five source rows and the incomplete coverage notice. The daemon
recorded the exact granted label and the Desktop acknowledgement. This
check confirmed live retrieval and rendering. The factual interpretation of
the real mail was not assessed, and no message details are recorded here.

## Sender lookup by conversational name

The owner asks in Spanish whether they have mail from a teacher. The disposable
mailbox puts a recent message from the teacher and a message that merely mentions
her in a granted school label. The sender's display name omits the honorific in
the request. Inbox is granted and has no matching messages. In `sender-empty-first`,
the simulated provider returns an empty first list response regardless of the
query. The model sees the request and can choose any available authorized route.

```sh
PYTHONPATH=.:tests .venv/bin/python docs/agent-loop/evidence/dojo-gmail-content-runner.py \
  MODEL sender /tmp/dojo-mail-sender.jsonl
```

Repeat with `sender-empty-first` and a fresh journal. Compare the answer with the
sender and mention in the fixture. Check that only authorized scopes were queried,
that any excerpts first appeared in a call with zero tools, and that the private
message details stayed out of conversation history. The runner simulates Gmail
matching and exercises real inference and the owner IPC path. Live Gmail query
semantics and native Desktop rendering are outside this exercise.

On November 26, all inference runs used `gpt-6-luna`.

- The first injected-empty attempt was blocked at local socket setup. It took
  0.041 seconds with zero Gmail or model calls.
  [Receipt](evidence/dojo-gmail-sender-empty-first-20261126-01.jsonl)
- The next injected-empty attempt exposed a defect in the development build.
  On a fresh conversation, the planner received no labels and stopped after
  an Inbox search. It took 13.529 seconds and reported 25,965 input and 306
  output tokens.
  [Receipt](evidence/dojo-gmail-sender-empty-first-20261126-02.jsonl)
- After fixing label disclosure on a fresh conversation, the injected-empty
  attempt used three searches and correctly distinguished the teacher's message
  from a mention. It took 23.843 seconds and reported 52,366 input and 305
  output tokens. The original card probe omitted the numeric citation prefix
  when checking the subject. The delivered text and fixture reads confirmed
  the matching source.
  [Receipt](evidence/dojo-gmail-sender-empty-first-20261126-03.jsonl)
- The first regular sender attempt retained the honorific even when it refined
  the search. It missed the message. It took 20.923 seconds and reported
  50,331 input and 232 output tokens.
  [Receipt](evidence/dojo-gmail-sender-20261126-01.jsonl)
- After strengthening the general sender-query guidance, the regular sender
  attempt refined an empty Inbox search to the school label. It cited the
  teacher's message in Spanish and did not attribute the other email to her.
  Only the final call saw excerpts, with zero tools. The correct source was
  in the card, the client acknowledged the reply, and no private message
  details appeared in history. It took 19.434 seconds and reported 40,116
  input and 349 output tokens.
  [Receipt](evidence/dojo-gmail-sender-20261126-02.jsonl)
- The injected-empty attempt on that same build searched the school label
  first, then Inbox. It stopped without returning to the school label and missed
  the message. The empty card identified both searched scopes. It took
  18.449 seconds and reported 40,314 input and 263 output tokens. Recovery
  from a false empty response in the best label was inconsistent across the
  development attempts.
  [Receipt](evidence/dojo-gmail-sender-empty-first-20261126-04.jsonl)

## Fuller review and A2UI

The `label-expanded` case supplies 12 disposable messages. The old deadline
is near the top of the results, and the replacement deadline is in source
8. Two other messages add preparation tasks, including a task with no separate
deadline and an office opening time without a timezone. Gmail's simulated
continuation makes coverage partial.

- The [initial run](evidence/dojo-gmail-label-expanded-20261125.jsonl) stopped
  on an unverified model login before any Gmail request.
- The [retest](evidence/dojo-gmail-label-expanded-retry-20261125.jsonl) made one
  exact-label list and 12 message reads. It reported the revised deadline in
  Mexico City time, cited sources 2 and 8, preserved the missing deadline and
  timezone, and cited the two preparation notices. Only the final call saw the
  revised deadline excerpt. The private A2UI result contained 12 source rows,
  and the client acknowledged it. The retest took 15.687 seconds and used
  40,571 input and 288 output tokens over two model calls.

The Critic prioritized action findings, prominent coverage, public-facing
names and dates without opaque IDs, and a keyboard-operable source disclosure.
In a disposable browser fixture using the delivered A2UI catalog, both cards
fit at 420 pixels. Enter opened the Gmail disclosure, retained focus, and
showed 12 sources with literal punctuation in a synthetic subject. Calendar
showed the expected Mexico City time, an all-day event with an inclusive
display end date, and an event with only a specified start time. These
observations cover the fixture interaction and the synthetic owner-worker run.
They leave general summary quality and screen-reader use unassessed.

## Action digest qualification

The Action digest uses the same owner worker and numbered source observations.
On the [initial structured run](evidence/dojo-gmail-action-digest-20261125.jsonl),
the model found the revised deadline and its two sources, but kept the deadline
in prose above the undated tasks in the plain-text fallback. The
[retest](evidence/dojo-gmail-action-digest-retry-20261125.jsonl) after clarifying
the prompt put registration in a dated row, cited the old and revised notices,
left the unspecified year and timezone unknown, and included the two undated
tasks. It returned four cited source rows, reported partial coverage, and
completed private pickup in 14.565 seconds over two model calls. Usage was
28,125 input and 354 output tokens. Both runs used synthetic provider messages
with real inference and preserved redacted conversation history.

The separate [Critic fixture](../../desktop/tests/critic-action-digest/README.md)
uses production projectors and the production Desktop renderer. The Critic
scored it 8.8/10 and passed it at 8.9/10 after tightening Markdown spacing and
widening the time rail. At 380 px, both cards fit without horizontal
scrolling. Tab and Enter opened source 8, moved focus to its excerpt, and
preserved the coverage note. The fixture also exercised literal provider
punctuation, empty results, local date groups, an overnight continuation, an
unspecified end time, and a multi-day all-day event. The rating covers these
synthetic states. General inference accuracy and screen readers were not assessed.

In a native window connected to the local Desktop daemon, the live Gmail
request reviewed 19 messages from the authorized label and showed partial
coverage. It rendered two action rows and seven cited email sources. Selecting
a source opened the disclosure, displayed the corresponding excerpt, and moved
focus to that source. A separate live Calendar request displayed one event
under its local date in the Mexico City timezone. Multi-day grouping was
exercised with the synthetic fixture. Live message and event content are omitted.

## Action digest visual adherence

The earlier 8.9/10 review covered browsing, interaction and result states. A
subsequent side-by-side review failed both cards against the approved mock.
Differences included typography, provider icons, the inline citation position,
date and time row spacing, and the expanded source styling.

After those corrections, the Critic independently recaptured the approved cards
and production renderer in Chromium. All 12 pairs had matching dimensions and
zero differing RGB pixels. The matrix covered 350 px and 670 px card widths,
light and dark themes, Gmail citations collapsed and expanded, and the Agenda
card with two day groups. It used matching synthetic data. The keyboard check
still opened the numbered citation and focused its exact source. The matrix
measures the matched card crops in Chromium. Live account results, other browser
engines and assistive technologies are outside the visual measurement.

### Evidence review feedback

The owner subsequently supplied the **Evidence review** mock and a screenshot of
a regular native Desktop Gmail summary. The Critic failed the Gmail layout. The
regular summary showed one column and an expanded disclosure, while the mock
shows a findings column with inline citation buttons and a visible source column
with excerpts. The conversation background also differed. The Critic failed the
current Calendar renderer against this mock because the events are displayed as
lists and the reference uses a Day / Time / Event table. Native Calendar, compact
and dark comparisons remain pending.

Visual acceptance requires zero differing pixels in matched captures using the
owner-selected variant, the native Desktop content route, identical synthetic
content, and a crop that includes the visible card surroundings. Each measured
state must pass individually. The earlier Chromium Action digest crop matches
apply to that matrix alone.

### Evidence review implementation

Desktop now presents the findings and cited excerpts side by side at wide
widths and stacks them at narrow widths. A bounded bare citation such as `[1]`
is linked to the matching observed source, and an unknown number remains
literal. Calendar renders the date-sorted events in a Day / Time / Event table.

With identical synthetic content, the Evidence review comparator found zero
differing pixels in 16 Chromium pairs. These include each card, their panel,
and Gmail with a source selected by pointer. The Critic independently captured
the native WebKit panel in light and dark at 350 px and 670 px. The first
programmatic activation showed the Desktop keyboard focus outline. Trusted
window-local pointer events exposed a remaining citation border transition,
which was removed from the citation button to match the reference. All eight
final native pairs matched exactly across the resting and pointer-selected
states, including each card and the surrounding panel. A separate keyboard
check confirmed visible focus on the exact cited excerpt.

In a separate run, the Critic submitted a single ordinary Gmail request from
the real native Desktop composer to a disposable owner daemon. The provider
and model were scripted. The reply rendered the wide evidence panel and made
the valid `[1]` a button. Selecting it focused the exact visible excerpt.
Unmatched `[2]` stayed literal. After pickup, the conversation ledger retained
the user and assistant turns and omitted the private excerpt.
