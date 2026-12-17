# Away from the Mac — Telegram continuity controls

December 16, 2026. Base `cca77139` plus the working Telegram changes. See the
accompanying away-from-Mac exercise for the full candidate and model judgment.

These controls used synthetic private chats in disposable SQLite stores.
Telegram, model decisions, time passage and interruption were simulated. The
worker, checkpoint, queue, authority checks, reminder delivery and one-shot
reply ledger were real. There were no live model calls, external sends or
billable tokens. No real macOS permission prompt was exercised.

## What happened

- In the [daemon exercise](../../../tests/test_owner_telegram_daemon_flow.py),
  the provider waited 2.1 seconds across an accelerated two-second processing
  lease. The test sampled the original and renewed expiration times while
  waiting. The worker returned the intended answer once, without repeating
  the decision. A separate provider timeout left one unconfirmed send. A
  simulated processor exception before the first checkpoint produced one
  failure response with zero provider calls for inference.
- The [continuity exercise](../../../tests/test_owner_telegram_continuity.py)
  reserved a shell operation and persisted its possible-dispatch marker. No
  shell command actually ran. Across four renewal samples the checkpoint
  remained byte-for-byte identical. Revoking the owner's address stopped
  renewal. The ordinary desktop recovery path could not reclaim this turn.
- The interruption control set the queue and worker timestamps six hours
  back after saving a one-time reminder and recording the shell marker. A
  newly opened queue rejected renewal of the expired lease. Only the right
  to report failure was reacquired. The simulated chat received this message
  once, and the assistant's conversation history gained one entry.

  > El recordatorio quedó guardado. Se interrumpió una operación en el Mac.
  > No pude confirmar el resultado. No la repetí. Revisa si hubo cambios antes
  > de volver a intentarlo.

  The failed checkpoint retained its original unresolved operation and
  budget. No shell arguments appeared in the reply. Advancing to the due
  time and checking twice produced exactly one independent reminder,
  “Revisa el proyecto.” The stored reminder reached completed status.
- Revocation, a changed chat, a persisted cancellation, shutdown, a missing
  binding from an older release and a superseding generation each prevented
  recovery and left the attempt count unchanged. A pending draft could be
  replaced before dispatch. A provider-accepted or uncertain dispatch could
  never be sent again.

## Reproduction and limits

The final Telegram selection passed 98 cases in 25.98 seconds.

```sh
TMPDIR=/private/tmp .venv/bin/python -m pytest -q tests/test_owner_telegram*.py tests/test_dojo_telegram_activity.py
```

The broader initial sandbox run had 143 passes and 34 failures, including
denied Unix socket creation. With local IPC available the checkpoint,
continuation, restart and elapsed-deadline selection passed 80 cases in
37.30 seconds. The pre-checkpoint exception control was added afterward.
Its first assertion incorrectly expected a delayed receipt reaction after
a failed turn. The actual failure text had arrived once. The final control
requires that text and no delayed reaction after the failed handoff.

```sh
TMPDIR=/private/tmp .venv/bin/python -m pytest -q tests/test_owner_atomic_checkpoint.py tests/test_owner_continuation_detached.py tests/test_owner_ready_restart.py tests/test_dojo_owner_elapsed_deadline.py
```

The recovery scan runs between turns. It does not interrupt a live command,
resend uncertain messages, notify historical unbound requests, or establish
whether the person saw a message. A hard crash before checkpoint creation
has no authenticated worker binding for automatic recovery. The normal
exception path can still report a failure under its original live claim.

## Follow-up cancellation check

After the change allowing cancellation after a saved reminder, the
[daemon reminder controls](../../../tests/test_owner_telegram_reminders.py)
passed five cases in 6.59 seconds. The added case used a simulated web fetch
in the same turn after saving a reminder. The owner's Desktop kill-switch IPC
returned `cancel_requested` while that fetch was blocked. After releasing it,
stopping the daemon, aging the worker timestamps by six hours and starting a
new daemon, the veto remained stored. There was no reply or recovery notice
for the cancelled research. The original chat received exactly the reminder
text once at the scheduled time. The agenda showed delivered status. The
scripted provider made two decisions. This control and the separate lost
provider acknowledgement case set the clock observation lifetime to zero
after saving the reminder to exercise a stale clock reading.
