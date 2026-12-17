# #435 · Calendar starter setup with a simulated provider

**The disposable path worked at both sizes. Live provider qualification remains open.**
The run used the Calendar sources at `007a4354` on December 17, 2026 UTC.
An unrelated timer change was in progress in the same checkout.
[Baseline hashes](hashes.txt) identify the exercised Calendar components
and fixtures in that revision. The first table shows the original behavior.
See the [recheck](#recheck) for the revised replies and private cards.

## Evidence

The [browser driver](exercise.cjs) used the Desktop app through the
[discovery fixture](../../../../../desktop/test-fixtures/skill-discovery.tsx).
Its navigation, starter inventory, login shell and unrelated services were
fixtures. The [bridge](bridge.py) forwarded account management and private
history to the actual daemon through a Unix socket. Each width used a new
profile, separate temporary SQLite store, memory credential backend and
synthetic account. The login handoff substituted a local HTTP callback and
scripted consent for the external browser and Google. Calendar MCP returned
fictional records. No live credentials, remote calendar or edits were used.

| Step | 1280 × 900 | 390 × 844 | Observation |
| --- | --- | --- | --- |
| No account | [Card](1280-fresh.png) | [Card](390-fresh.png) | Both capabilities required a connection. The first owner request made no provider call. |
| Reading | [Settings](1280-read-settings.png) | [Settings](390-read-settings.png) | The starter link opened the read service. The UI requested only identity and event reading via simulated consent, then saved the exact calendar and expiry. |
| Read only | [Card](1280-read.png) | [Card](390-read.png) | Reading was granted. Editing still required connection. The read grant failed an edit proposal before any provider call. |
| Owner history | [Events](1280-events.png) | [Events](390-events.png) | One list operation. The synthetic 09:15–10:15 appointment and all-day event appeared in Mexico City time. Cancelled event and private description were absent. |
| Editing | [Settings](1280-edit-settings.png) | [Settings](390-edit-settings.png) | Separate setup and consent for event editing. Each edit requires private Desktop approval. |
| Both grants | [Card](1280-both.png) | [Card](390-both.png) | The card correctly left account matching unverified. |
| Pending proposal | [Review](1280-review.png) | [Review](390-review.png) | The owner IPC proposal read the synthetic event once. Only the owner could see the review. Desktop showed Workshop A and proposed Workshop B. Dismissal cleared the review with zero writes. |
| After revocation | [Card](1280-revoked.png) | [Card](390-revoked.png) | The bridge revoked editing first and reading second via owner IPC. The remaining read grant stayed visible after the first revocation. After both, each row required a grant. |
| Reloaded history | [After](1280-after-revocation.png) | [After](390-after-revocation.png) | The verified private card disappeared and the repeated request made zero provider calls. |

[Wide run](1280.json) took 5.830 seconds. [Compact run](390.json) took
5.620 seconds. Chrome 159 in headless mode. Each run submitted the same
Spanish agenda goal to the owner worker over IPC before, during and after
authorization. The [scripted provider](../../../../../tests/test_owner_calendar.py)
selected the agenda tool and a fixed window, with **no reply language tag**.
Six scripted calls per width, no live model or billed tokens. All six drafts
were acknowledged. The event title was absent from model prompts and stored
plain conversation text. The private card is a separate verified projection.

The scripted runs returned English for the Spanish request. After local
revocation the owner reply repeated connection guidance even though the
account remained connected. Settings more precisely requested a new grant.
This test establishes what the harness rendered given the scripted decisions.
It cannot determine whether a model would choose the same actions or language.

## Recheck

The [original Spanish conversations](../owner-before.jsonl) with
`gpt-6.1-terra` selected the right language and Mexico City window in all
three cases. The original formatter overrode that choice. In particular,
it told a connected owner to connect again after a grant was revoked.
The model spent six calls, 121,997 input tokens, 465 output tokens and
37.502 seconds across the three tasks. Sensei held all three replies.

The revised delivery path uses the recorded reply language. The same
access failure can mean either a missing account or a missing grant.
The guidance names both Settings controls and conditions without guessing.
The [Spanish](../owner-es.jsonl) and [English](../owner-en.jsonl) model
rechecks covered fresh, granted and revoked access. Twelve calls used
243,913 input and 889 output tokens over 73.719 summed seconds. Each language
produced one authorized list, zero reads without access and three acknowledged
answers. The provider and data were simulated. These runs cover private
pickup and plain history. The browser exercises below cover restoration.
Untagged decisions retain the original English fallback. Other languages
and models were outside these trials.

| Final scripted Desktop | First reply | Restored events | After revocation | Elapsed |
| --- | --- | --- | --- | --- |
| [1280 × 900](recheck/1280.json) | [Setup](recheck/1280-first-reply.png) | [Agenda](recheck/1280-events.png) | [History](recheck/1280-after-revocation.png) | 5.666 s |
| [390 × 844](recheck/390.json) | [Setup](recheck/390-first-reply.png) | [Agenda](recheck/390-events.png) | [History](recheck/390-after-revocation.png) | 5.001 s |

The recheck injects only the observed Spanish tag into the scripted first
decision. All three delivered replies at each width matched the Spanish
model runs. The first attempt lost the card on reload because eligibility
recognized only the English receipt. Both receipts are now recognized and
authority is revalidated. The Critic and Tester caught English column labels
and a wrapping year. The last run shows Día, Hora and Evento with the year
retained in the title. Both widths passed after these changes. The [tests](../../../../../tests/test_owner_calendar_language.py)
also cover partial results in both languages, revocation, tampered history
and an older English receipt with Spanish metadata.

## What a live trial still needs

Use a separately authorized disposable Google test account with one synthetic
calendar, a supported Desktop OAuth registration with a loopback redirect,
and Google Calendar MCP enabled for that project. Follow the
[Calendar guide](../../../../family-calendar.md) to grant reading and editing
separately on the exact calendar. Record the identified build, compare the
owner read with the provider view, dismiss any proposed edit, revoke the
test grants and repeat the access checks. Keep secrets and identifiers out of
evidence. No write is authorized by this rehearsal.

[Issue #208](https://github.com/khabaznak/alphonse-agent/issues/208) tracks
distribution qualification independently. [Issue #380](https://github.com/khabaznak/alphonse-agent/issues/380)
distinguishes settings from verified live access. No disposable external
account was available for this run. OAuth exchange, provider availability,
real account revocation and packaged rendering remain unverified.

## Reproduction

From the repository root with Desktop dependencies, Chrome, the Python test
environment and Playwright installed, run Vite in its own terminal. The
driver used Playwright 1.66.0-alpha-2026-12-10. Set NODE_PATH to its parent
node_modules directory if installed outside the project.

```sh
(cd desktop && ./node_modules/.bin/vite --host 127.0.0.1 --port 14535 --strictPort)
```

```sh
e=docs/agent-loop/evidence/verification-431-435/calendar
shasum -a 256 -c "$e/recheck/hashes.txt"
node "$e/exercise.cjs" "$(mktemp -d)"
.venv/bin/python -m pytest -q tests/test_owner_calendar.py tests/test_calendar_mcp_edits.py tests/test_google_client_config.py tests/test_calendar_acquisition.py tests/test_google_mcp.py tests/test_integration_management.py
(cd desktop && npm test -- src/AccountServiceCards.test.tsx src/AccountServiceDetail.test.tsx src/CalendarEditReviews.test.tsx src/SkillDiscovery.test.tsx)
```

Use `--baseline` after the output directory when running the driver with
the original product at `007a4354`. Check `hashes.txt` against that revision.
To repeat the live inference trials with configured Codex access, run
`PYTHONPATH=.:tests .venv/bin/python "$e/../owner_read.py" "$(mktemp -d)/owner.jsonl" es`
and repeat with `en`. This sends synthetic requests to the model.

The baseline Python checks passed 165 tests in 22.08 seconds. All 28 Desktop checks
passed in 1.68 seconds. Early fixture attempts encountered a thread-bound
in-memory project store, an omitted receipt-list action and a navigation
timeout after loading history. The final fixture uses a file-backed project
registry and handles the read-only receipts action. The driver reopens the
starter before selecting editing.
