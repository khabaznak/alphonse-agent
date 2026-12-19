# Reminders & timers

Open **Reminders & timers** in the sidebar of the local owner’s Desktop.
Use **Timers** to start now or **Reminders** to schedule a notification.
[Recurring reminders](desktop-reminder-series.md) keep their local time.
Timers measure elapsed time from the moment the daemon accepts a start.

## Examples

| Goal | What to ask for |
| --- | --- |
| Monthly Desktop reminder | “Remind me to check the water filter on the last day of every month at 09:15.” |
| Plan only | “I have 45 minutes to tidy the kitchen, shower and dress. Leave a five-minute buffer. Give me a plan only.” |
| Countdown | “Start a 25-minute timer called Focus now.” |
| Timebox | “Start a 45-minute timer now. Kitchen 15 minutes, shower 10, dress 15, buffer 5.” |
| Fixed beats | “Start ten equally spaced cues, one every three seconds.” The first cue is at 3 seconds and the last at 30. |
| Work and rest | “Start six 40-second efforts with 20 seconds of rest only between efforts.” Five rests give a finish at 5 minutes 40 seconds. |
| Save and reuse | “Save a preset called Calm with one minute of breathing and one minute of rest. Do not start it.” Later, “Start my saved Calm preset now.” |

The owner conversation can save a named routine in the owner database or
start a saved routine by exact title. A duplicate name cannot overwrite it.
Use the panel to distinguish simultaneous timers and control one immediately.
Pause, resume, add a minute, move to the next phase or stop. Conversation
takes time for planning and review. A conversational start begins at commit,
so use direct controls for time-sensitive changes.

For a multi-step start, the English or Spanish confirmation gives the total
and the first and last cue times from the accepted start. In the six-effort
example, the first cue is at 0:40 and the last at 5:40.

## What the cues tell you

Keep the same Desktop open, connected and awake. The panel and the floating
alert show transitions. Sound depends on Desktop notification settings,
the panel mute control and the device. A cue means a time boundary passed.
Only the person doing the activity can confirm they finished it.

The daemon runs one local worker independent of inference. A connected
Desktop listens for new sessions and samples running sessions near phase
boundaries. A cue is issued once for a single local consumer. It expires
within 250 ms of the boundary, sooner for shorter phases. Late or superseded
cues can be skipped. A lost response can lose an alert. The durable session
records elapsed time and the dispatch outcome. An issued cue establishes
neither playback nor human receipt.

During sleep, whether elapsed time advances depends on the platform clock.
After a restart, the daemon uses the UTC gap, counts missed boundaries and
pauses on a backward clock change. Check the remaining time before resuming.
Closing Desktop can silence alerts while a session continues. Stopping cancels
the remaining sequence. Pausing preserves time left.

If Desktop saw a timer running and missed its final cue, open **Timers**.
After a reconnect or relaunch, Desktop checks the saved result for that owner.
When the daemon confirms that time elapsed, the panel shows a quiet update
you can dismiss. It does not replay the sound. Cancellation clears the check.
If the outcome is unavailable, choose **Check again** or reconnect. Dismissing
the warning clears all unresolved timer checks on this Desktop.

Recovery across launches uses only timer IDs saved in this owner's local
Desktop profile. Clearing that storage or switching devices can lose these
checks. A timer that started and ended while Desktop was closed may never
have been seen here. See the [recovery rehearsal](agent-loop/evidence/verification-431-435/recovery/review.md).

On macOS a player error can trigger a sound warning even after the visual
alert appears. A successful player exit cannot tell you whether the device
was audible. Mute stops sound requests and leaves the visual cues available.

See [session tests](../tests/test_timed_sessions.py), [owner controls](../tests/test_owner_timers.py)
and [Dojo evidence](agent-loop/evidence/skills-419-final/review.md).
