# Desktop attention and closure

December 21, 2026 · Based on `7a283b46` · Disposable profiles only

The [initial review](../desktop-attention-audit/review.md) found that a
confirmed follow-up could block sending, eight scheduled answers could
cover a reminder, and a 101st reminder could make every reminder
unavailable. The [Critic](critic/README.md) reviewed the rendered changes.
The [Tester](tester.md) independently exercised the owner socket and Desktop
components. The [attention and closure principle](../../../design/attention-and-closure.md)
guides which items can be put away.

## What was exercised

The [Desktop fixture](../../../../desktop/test-fixtures/attention.tsx) mounts
the shell with a fictional account and simulated IPC. Run the Desktop Vite
server and open `/test-fixtures/attention.html?case=overlap-error` in a
disposable browser profile. Select other cases with the same query parameter.
Use separate storage between cases when testing persistence.

| Cases | Expected observation |
| --- | --- |
| `drafts`, `crowded` | Finished messages, protected updates and submitted copies stay in Message history. The count includes each separate entry. A new message can be sent. |
| `unresolved`, `uncertain` | A retry of the same text waits for confirmation. A positive check clears only the unchanged blocked retry. Moving a warning to history is reversible and never repeats or cancels the work. |
| `overlap`, `overlap-error` | Send, reminder dismissal and results work independently. Clearing answers leaves the live question in Work. A failed reminder dismissal offers Put away. Pending acknowledgements retry, including for hidden results. |
| `overcap`, `invalid` | Reminder 101 is manageable on page five. An unreadable local request can be set aside without creating anything. The new draft survives until explicitly saved. |
| `questions`, `owner`, `checks` | The last question can be reviewed and dismissed with confirmation. Management requests for project checks depend on daemon availability. Project and schedule settings still work. |

## Owner socket and restart

The [restart regression](../../../../tests/test_dojo_commitment_recovery.py)
ran a private Unix socket, SQLite store and a paused scripted provider.
During a request for a list of fruit, the owner saved and submitted a
planning update and queued a follow-up. A read between saving and sending
left each request unresolved. Exact receipts advanced both to submitted.
After both replies were acknowledged, restarting retained both receipts,
the completed follow-up and its required update. No work was replayed.
Three scripted planning calls ran. The same profile returned 101 distinct
future reminders sharing a due time across two reads of 100 and one.

The first test attempt checked a held message before the daemon released
it. The regression now waits for readiness within the fixture deadline.
A separate dashboard call through that fixture hit a thread-bound SQLite
connection. The dashboard permission check runs via the verified dispatch
path in [the dashboard tests](../../../../tests/test_work_dashboard.py).
Browser traces cover both supported and unavailable project checks.

**Sensei PASS** for recovery mechanics. Ownership, insight, resilience,
accountability, resourcefulness and proactiveness each scored 2/2. Creativity
and live model judgment were outside scope. Matching evidence allowed
Alphonse to retire a warning. Missing or conflicting evidence left the
submission open to an explicit check. The independent run passed 40 Python
and 24 Desktop checks. A follow-up check passed six tests covering scheduled
results, including a simultaneous acknowledgement and local storage failure.
The reviewed source and test blobs were `b50afd30` and `59851253`.
The subsequent history count changes only the disclosure label.

## Integrated checks and limits

The Desktop production build and TypeScript check passed. Vite warned
about the size of the main JavaScript bundle. All 607 Desktop tests and
127 focused Python tests passed. The independent runs overlap these totals.
No live inference, provider messages, native notifications, installed app
or household data were used. Preferences for hiding warnings are per owner
on this device. When both storage and acknowledgement fail, a temporary
message explains that notices can return after restart.
