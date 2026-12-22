# Where Desktop keeps asking for attention

December 20, 2026 · Desktop and daemon at `7a283b46` · Review only

**Critic HOLD · 4/10** for the tested workflows. Start with **Conversation**.
A successful follow-up can block a new
message, then sit above the composer indefinitely after both answers have
been acknowledged. A separate problem puts scheduled results on top of
reminders. Both interfere with the next thing the person wants to do.

This review applies the [attention and closure principle](../../../design/attention-and-closure.md)
beyond commitment review. The [Critic's rendered checks](critic/README.md) used
fictional records. The runtime checks below used private sockets and
disposable SQLite profiles. No one tested on a household account.

## Recommended order

| Priority | Where to look | What the person experiences | What would count as fixed |
| --- | --- | --- | --- |
| 1 | Conversation → Saved message drafts | A confirmed queue or task update can still say “Submission needs checking” and block the next message. | Reconcile the exact saved request automatically. Leave only genuinely uncertain submissions for review. Successful checks retire stale errors. |
| 2 | Conversation → Messages to send later and Updates to current task | A completed message and the update it depended on survive restart. Neither can be removed. | Put finished items in history. Let the owner acknowledge an uncertain outcome without deleting the dependency or replaying work. |
| 3 | Bottom-right scheduled task results and reminders | One stack covers the other's Dismiss button. In an acknowledgement outage even the top buttons are disabled. | Show one compact alert with a reachable list. Let the person put it away while acknowledgement retries independently. Keep outstanding decisions accessible. |
| 4 | Reminders & timers → Reminders | The 101st open reminder makes the entire list unavailable. Retry repeats the failure. | Page the list and keep management controls available. Verify that reminder 101 is reachable after restart. |
| 5 | Reminders & timers → New reminder | A damaged local pending request can block new one-time reminders without a way to stop tracking it. | Offer an explicit way to set aside the unreadable local entry. Explain that an earlier reminder may still exist. Never resend it automatically. |

The first three can occur during ordinary use. The last two need particular data
conditions. **Clear all** should apply only to informational records. A
queued message, a future reminder or an approval still represents a real
choice. Clearing a warning must never send, cancel, approve, delete, or
claim an uncertain result.

## Evidence and regression cases

The rendered cases show the [blocked composer](critic/blocked-1280.png),
[what remained after checking](critic/after-1280.png),
[overlapping results](critic/overlap-760.png), the
[unavailable reminder list](critic/cap-390.png) and the
[failed reminder save](critic/invalid-390.png).

### 1 and 2 · Follow a message through completion

I used the [Dojo worker](../../../../alphonse/agent_v2/evaluation/dojo_recurring_commitments.py)
and the scripted [paused provider](../../../../alphonse/agent_v2/evaluation/dojo_held_followups.py).
During a request for a list of fruit, I saved and submitted “Use green
apples” as an update, checked the submission, then saved and queued “Add
pears”. Each operation used its own request ID. I released the provider,
picked up both answers and acknowledged both over the owner socket.

| Observation | Draft for “Add pears” | Follow-up | Task update |
| --- | --- | --- | --- |
| Queue accepted | Unresolved | Waiting, removable | Cannot remove while the follow-up depends on it |
| Both answers acknowledged | Still unresolved | Completed, no removal | Included in planning, still blocked |
| Check submission, delete the two saved draft copies, restart | Gone | Completed, no removal | Still blocked by a dependent follow-up |

The worker returned `owner_followup_already_released` and
`owner_steer_dependent_followups` on the two removal attempts. The simulation
used three scripted planning calls. It checks state transitions only.

The [composer](../../../../desktop/src/App.tsx) saves before queueing or
updating, retains the draft and checks for unresolved submissions before
the next send. [Check submission](../../../../alphonse/agent_v2/owner_composer_drafts.py)
can establish submission. Deleting that copy cannot clear the other rows.
The [follow-up list](../../../../alphonse/agent_v2/owner_followups.py)
derives “completed” for display while storage still says “released”.
The [task update guard](../../../../alphonse/agent_v2/owner_steering.py)
continues to see that dependency. Preserve the guard. Separate visibility
from deleting evidence needed by later work.

Rehearse a successful send, a lost response, a failed predecessor and a
new unrelated message. After restart, expect no stale prompt, no duplicate
submission and a way to review any genuinely unknown outcome.

### 3 · Two alerts compete for the same space

[Scheduled results](../../../../desktop/src/OwnerScheduledResults.tsx)
and [reminders](../../../../desktop/src/OwnerReminders.tsx) both attach to
the page using the same [fixed position](../../../../desktop/src/styles.css).
Every result stays in the displayed list until dismissed individually.
Dismiss is disabled until the server confirms presentation. Acknowledging
presentation establishes neither reading nor completion.

Test eight results alongside a due reminder with acknowledgement working
and failing. Confirm the reminder and composer stay reachable by mouse and
keyboard, even when the connection stays down. A new result should not
bring back previously cleared ones.

### 4 · A full reminder list

On an empty temporary owner daemon I created 101 future one-time reminders
with distinct request IDs through `owner_reminder_create`. At 100 the list
returned 100 entries. The next create returned `pending`, then
`owner_reminder_list` raised `owner_reminders_too_many` before and after
restart. The test retained the final ID separately. Cancelling only that
synthetic entry restored the other 100 rows. The panel itself had no
access to those IDs while the list failed.

[Storage](../../../../alphonse/agent_v2/owner_desktop_reminders.py) accepts
the extra entry but refuses an oversized list. The [reminder panel](../../../../desktop/src/ReminderSchedule.tsx)
hides its rows and controls on error. This checks list access, not whether
any particular due alert will fire.

### 5 · A damaged pending request

The [saved request reader](../../../../desktop/src/ownerReminderSubmission.ts)
rejects malformed data. [Stop tracking](../../../../desktop/src/OwnerReminders.tsx)
appears only after a successful parse. The one-time creation path reads the
same entry before sending, so an invalid entry survives a reload and blocks
another save. Test malformed data separately from a valid request with an
unknown outcome. Preserve Check, Retry and Stop tracking for valid requests.

## Other surfaces and limits

- **Work and Household.** Current owner questions have a dismissal path in
  Work. The Critic cleared two, one at a time. For the last question the
  most prominent button offered a reply. The smaller count opened the
  dismissal path. Household rechecks membership and routes current questions to Work.
  Previous questions are collapsed in Conversation. Keep live Gmail,
  calendar and continuation decisions explicit.
- **Request history.** Conversation shows a collapsed Request status.
  The separate bulk recovery panel has controls in a fixture. Its presence
  in source does not establish a reachable bulk action in the shipped shell.
  Historical details behind a disclosure are lower priority than a notice
  blocking the composer.
- **Manage schedules and project settings.** A separate recurring error
  deserves a small fix. The signed build in a disposable profile returned
  a valid account catalog but rejected both `findings` and `project` with
  `owner_only_account_action_unavailable`. The [panels](../../../../desktop/src/OptionalIntegrations.tsx)
  request them every 15 seconds while mounted and render the error as status
  text. Hide unsupported controls in owner mode and preserve the
  [permission boundary](../../../../alphonse/agent_v2/ipc.py). This is one
  recurring error, not evidence of an expanding findings inbox.
- **Dreaming and reminders.** Dismiss and Undo worked for a suggestion.
  After dismissal and a trip to Settings the suggestion stayed hidden.
  In a healthy reminder list, Mark reviewed removed one of six unconfirmed
  entries and the other five remained after reopening.
- **Settings, widgets and integrations.** Source inspection found current
  connection states, access and cleanup actions, and links to underlying
  items. A disconnected account or an unverifiable care record needs an
  accurate status. Hiding the status cannot repair the source. Third-party
  sign-in, actual provider decisions, and native OS notification retention
  were outside the exercise.

No live model or delivery provider was used. The first Dojo integration
probe used separate stores and could not check account access. A second
probe aligned the integration store but its catalog used a thread-bound
fixture. The signed build with a single disposable profile supplied the
account evidence reported above. Browser checks and private daemon checks
were separate. The installed application and household records were left
alone.
