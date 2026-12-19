# Weekly and monthly Desktop reminders

In a private owner conversation, try “Remind me to put out the recycling
every Monday, Wednesday and Friday at 07:00.” A one-time reminder still uses
an exact due time. A series starts at the next matching local time and repeats
indefinitely. The confirmation shows the message, selected days, next time,
timezone and Desktop availability. Reminders require an open, connected
Desktop. A saved notification does not establish that anyone saw it or did
the underlying task.

Recurring alerts are available on Desktop. A request for Telegram recurrence
leaves the schedule unchanged. For a one-time reminder in the original
private Telegram chat, Alphonse records provider acceptance only when the
receipt confirms that chat and supplies a valid message ID. If the reply is
missing or ambiguous, delivery stays unconfirmed. Check the chat before
requesting another send. Restarting does not automatically resend it.
See the [delivery rehearsal](agent-loop/evidence/skills-419-final/telegram/review.md).

## Choosing a monthly date

In **Reminders & timers** open **Reminders**, then **New reminder**. Set
**Repeat** to **Monthly**, pick the day and time, and check the next
Desktop date and time zone before saving. Use **Recheck** if the date
passes or the time zone changes while the form is open. You can also ask
“Remind me to check the water filter on the 15th of every month at 09:15”
or “Recuérdame revisar el filtro el último día de cada mes a las 09:15”.

**Last day** includes February 28, or February 29 in leap years. A numbered
date skips months that lack that day. For example, day 31 goes from January
to March. Specify which behavior you intend when requesting a month end.
The saved time zone stays fixed even if you travel or change your default.
An imported rule keeps its original time zone. Check the next local
occurrence and agree to Desktop delivery before replacing a legacy schedule.
If the requested channel is unavailable, leave the original in place until
you decide.

## Delivery policy

The [owner worker](../alphonse/agent_v2/core/intelligence/simple_loop/owner_reminder_create.py)
uses an observed clock, a separate review of owner intent and the same
claim-fenced transaction for the save and the task checkpoint. The host
accepts a single offset timestamp or a series with local HH:MM and a day
of the month or selected weekdays numbered Monday 0 through Sunday 6. Daily uses all seven days.
Workdays use Monday through Friday. A single selected day repeats weekly.
Changing the owner's timezone later leaves existing rules in their saved zone.

The [series store](../alphonse/agent_v2/desktop_reminder_series.py) reuses
the scheduler's recurrence calculation. Spring gaps skip a nonexistent time
and repeated times use the first occurrence. After downtime, expired local
dates are skipped. A matching alert from today can still be offered late.
One-time reminders retain the existing late-offer policy. A separate Desktop
poll claims the current alert and advances a series in the same transaction.
No model call is needed. A previously offered reminder can remain unconfirmed
after a crash. Review it explicitly to clear it. An acknowledgment confirms
the client action only. Desktop can present a single alert at a time, so a
visible alert awaiting dismissal can delay others.

Telegram's direct one-time reminders retain their original chat and provider
receipt checks. Recurrence here is limited to Desktop. Other destinations
and bounded date ranges require clarification or another
supported workflow. A plain notification cannot authorize running scheduled
work. Existing daily commitments keep their own execution and completion log.

## Controls and recovery

The authenticated local owner can create a series via
`owner_reminder_series_create` with `message`, `local_time`, `weekdays` and
`request_id`. Use `owner_reminder_list` to inspect current state. Reuse the
same 32-character lowercase hexadecimal request ID on exact retries. The
command receipt records the original operation. Refresh before acting on a
possibly changed occurrence.

For a monthly series, call `owner_reminder_monthly_preview` with `id`
(null for a new series or the pending occurrence ID for edits), `local_time`
and `month_day` (1–31 or -1 for last day). Include `month_day`, empty
`weekdays` and the returned `preview` object containing `due_at` and
`timezone` on create or edit. The daemon recomputes the preview when saving
and rejects a changed date or zone. Edits keep the series type and time
zone and cannot rearm an already offered slot after a clock rollback.

`owner_reminder_control` takes the occurrence `id`, a fresh `request_id`,
an `action` and an object named `values`. A replacement changes the pending
ID, so stale controls fail. The existing one-time cancel and offered-message
acknowledgment and resolution paths remain available.

| Action | Values and scope |
| --- | --- |
| edit | Message and an offset timestamp as `message` and `due_at`. Changes the pending alert only. |
| snooze | Postpone by a positive number of minutes from the later of now and the due time. A pending series alert must remain before the following slot. An already offered alert gets a separate one-time follow-up. Later series actions leave that follow-up intact. |
| skip | Empty object. Advance past the next occurrence. |
| pause, resume | Empty object. Suppress offers while paused. Resume skips expired slots. |
| edit_series | Replace `message`, `local_time` and `weekdays` together and recalculate the next slot. Monthly edits also require `month_day` and `preview`. |
| cancel_series | Empty object. Stop future scheduled occurrences. Prior offers retain their evidence. |

See [clock and recovery tests](../tests/test_desktop_reminder_series.py),
[conversation and blocked inference checks](../tests/test_owner_conversational_reminder.py)
and [authenticated IPC tests](../tests/test_owner_desktop_reminders.py).
