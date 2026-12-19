# Reviewing commitments

The local owner can inspect delivery records and schedules before choosing a
change. Reviewing a record never sends a message, retries work, advances a
schedule or creates a table. A problem with one commitment does not stop
unrelated work. Keep a record unchanged when ownership or an earlier effect
is uncertain.

The [attention and closure principle](design/attention-and-closure.md)
guides how warnings should be presented. [Issue #446](https://github.com/khabaznak/alphonse-agent/issues/446)
tracks dismissal and restoration separately from the recovery actions below.

## What the numbers mean

The [shared inventory](../alphonse/agent_v2/commitment_recovery.py) reads
one SQLite snapshot after the caller authenticates the local owner. It checks
the active administrator again against that database. It accepts a connection
with `sqlite3.Row`, an active transaction, the canonical owner ID, and an
optional aware clock value. A query-only transaction is sufficient for
`inventory` and `receipt`.

| Field | Meaning |
| --- | --- |
| `counts.pending` | Owner outbox work on a current route, including valid live claims and queued retries. This counts pending records and makes no promise of delivery. |
| `outbound_counts` | The same total split into pending, claimed and retry_wait states. |
| `counts.due` | Verified owner prompt schedules or direct Telegram reminders due for dispatch. A staged occurrence belongs to the inbound queue and is counted there once. |
| `counts.legacy` | Retired-route notices and old schedules identified as legacy work. Some are linked or paused and have limited actions. |
| `counts.uncertain` | Records with unknown effects, failed attempts or unverifiable recipients, including dismissed warnings. These are disjoint from the legacy total. |
| `counts.resolved` | Decisions committed through this recovery flow. Their receipts appear in `history`. |

These figures cover the owner's outbox and prompt and Telegram schedules.
The Desktop reminder inbox, project maintenance jobs and other household
members' queues have separate status surfaces. A valid Desktop outbox route
can have a legacy provider key. Only the retired terminal integration
identifies a terminal notice.

Each entry in `items` has an opaque ID, a version, a title, a reason, its
impact and channel, relevant UTC timestamps, and the available actions.
An empty action list means no repair is available. The summary distinguishes a missed
slot from an interrupted attempt. A provider accepting a message proves
neither human receipt nor completion of the activity. The `local` alias
does not establish a current owner. Protected notices carry no body.
`private_review_eligible` restricts optional background study to personal
risks. It grants no authority to change records or contact someone.

## Finishing a review

The warning count includes only items with `attention=active`. In **Work →
Review commitments**, choose **Dismiss warning** to keep a record in history
without changing the work. Choose **Undo** immediately or open the record
later under **History** and choose **Restore warning**. Back and Escape leave the decision
open. In private conversation, the owner can ask Alphonse to dismiss or
restore a specific warning. Ask about earlier delivery at any time.

Only active warnings appear expanded when the panel opens. Expand **Other
records** to see older notices and schedules, including protected records.
Choose **Clear from review** on one record or **Clear all** for the group.
Both move records to **History**. Choose **Undo** to reverse the last clear,
or open a record in **History** and choose **Restore to review** later.
This returns it to **Other records** without creating a warning.

Desktop saves this list preference separately for each owner. It leaves
outbox entries, schedules, delivery evidence and permissions intact.
The `owner_commitment_visibility` request takes an action (`clear` or
`restore`) and the selected IDs with their observed `visibility_version`.
The daemon checks all selected records in a single write transaction.
A stale record or an active warning invalidates the whole request.
New arrivals stay outside the selection. Desktop checks the result against
a fresh inventory. The preference survives restart and never suppresses
a new active warning.

The owner IPC method `owner_commitment_attention` takes the observed `id`,
`version`, `action` (dismiss or restore) and a stable `request_id`. Each
decision is separate from resolution history. The daemon checks authority
and the exact preview when saving. It binds dismissal to the person,
occurrence and risk. Renaming an item or refreshing the screen keeps that
decision. A new attempt, a changed risk or a new occurrence can warrant
another warning. Dismissing a connection warning leaves the channel's
actual state visible in Settings. **Check integrations** opens that view
without changing any settings.

A verified past one-time reminder can go straight to history when the old
worker has retired or a stopped occurrence has no remaining path to run
and no outstanding effects. A passed due date alone is insufficient.
Where eligible, **New reminder…** opens an editable draft. Choose a
future time in the computer's time zone and review the private Desktop
destination. Times that repeat or disappear at a clock change need another
choice. Desktop must be open to show the alert.

Only explicit confirmation calls `owner_commitment_reminder` with the
observed `id`, `version`, edited `message`, `due_at` and the preview's
`reminder_request_id` as `request_id`. The daemon verifies eligibility and
saves through the usual reminder store under one write lock. The same
occurrence keeps its request ID across restarts. Desktop checks the saved
message and time through `owner_reminder_lookup` even if the reply was lost.
Reopening the record offers the saved receipt. The original schedule stays
unchanged.

## Decisions and interruption recovery

The local IPC methods are `owner_commitment_review` with no parameters and
`owner_commitment_resolve` with the exact preview's `id`, `version`, chosen
`action` and a stable `request_id` of 32 lowercase hexadecimal characters.
The caller starts a write transaction with `BEGIN IMMEDIATE` and commits
only after the operation succeeds. The ledger rechecks authority and reads
the decision again under the write lock. A changed item or next occurrence
requires a new preview and decision.

- **Archive** keeps an unattempted, unlinked terminal notice on a retired
  route. It records the decision without claiming successful delivery.
- **Cancel** preserves the old schedule and its history. A paused schedule
  stays paused until the owner decides. Recovery cannot resume it.
- **Replace** previews one owner-addressed monthly Desktop reminder with
  its message, local time, time zone, day and next future occurrence. It
  supports a single numbered day or the last day. It skips nonexistent
  dates. Rules with a start constraint, end condition, multiple slots or
  unsupported cadence require separate review. A project link, prior
  execution, additional recipient or uncertain route prevents conversion.

Replacement creates and checks the successor, its pending occurrence, and
the local rule before cancelling the predecessor. The resolution receipt
links the old item's ID to the successor series ID and first due instant.
All steps share one transaction. An interruption before commit leaves the
original intact. An interruption after commit can lose the reply. Reopen
the inventory and look up the original decision in `history`, or retry
the identical request with the original request ID. An exact replay returns
the stored receipt without creating another series. A reused request ID
with different parameters fails. Do not create a second reminder to test
the outcome. If the records already conflict or access has changed, leave
them unchanged for investigation.

[Disposable ledger tests](../tests/test_commitment_recovery.py) cover
repeatable reads, revoked access, expired claims, interrupted replacement,
provider acceptance and idempotent replay.

## Reviewing a problem

In the private Desktop conversation ask which notices are pending and why,
or open **Work → Review commitments**. The owner view checks again on
focus and during the existing recovery refresh. It shows one warning for
actionable risks. The owner can leave every item unchanged. A missing
or disabled connection needs attention even while Dreaming is off.
Current outbox counts describe outstanding work. They do not guarantee
that the owner-only daemon dispatches it. A worker claiming an occurrence
does not establish that a provider was contacted.

A conversational recovery uses the same item version and receipt as
Desktop. It requires a direct local owner request, a fresh observation,
an explicit authorized choice, and the original active claim. Changing a
candidate while Alphonse is considering it withdraws the prior preview.
Ask for a new review if the result is uncertain. Monthly replacement
requires agreement on the next local occurrence and Desktop as destination.
See [monthly reminder rules](desktop-reminder-series.md).

Under **Settings → Dreaming**, the owner can separately opt into reviewing
missed and at-risk commitments. The provider receives limited private
summaries for the selected period. A verified missed slot is dated by its
due time, even when the schedule was created long ago. A suggestion can
open an editable request. Drafting, dismissing or undoing a dismissal
does not change the underlying commitment.

## Later comparison on an existing installation

Only begin after separate owner authorization. Use a read-only connection
to an approved, consistent snapshot. Do not launch the candidate daemon
against the household database to perform the comparison.

1. Check the selected account and the database shared by the queue,
   outbox and scheduler. Stop if their identities disagree.
2. Within one read transaction, compare the inventory with independent
   counts by route, claim and due time. Account for linked and retired
   items and separate worker claims from provider receipts.
3. Inspect replacement previews against the original local rule and
   destination. Record only totals and discrepancies outside the profile.
4. Repeat the read at the same instant. Verify unchanged records, no
   new deliveries and no newly scheduled work. Seek a separate owner
   decision for any corrective operation. Leave unresolved effects alone.
