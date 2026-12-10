# Work recovery review, December 10, 2026

The candidate is the working tree based on `b988f7aa`. The recovery changes
bind a dismissal to the warning displayed when the owner acted. The Desktop
kill switch can reach the cancellation handler while a question reply is
selected.

## The Tester — PASS

The Tester ran 18 tests across Telegram recovery, Telegram handoff, and Bash
recovery. An independent probe used the peer-verified owner IPC dispatcher,
temporary SQLite, and a simulated Telegram provider. The probe accepted a
reply after the daemon had classified two warnings for dismissal and before
it opened the write transaction. The whole stale batch was rejected. The
new reconciliation warning and the unchanged second warning both stayed
visible. A stale retry was rejected, an invalid bulk restore rolled back,
and a fresh dismissal and restore succeeded. The simulated provider recorded
one send. Reconciliation removed the resolved warning.

Restart persistence, owner scoping, and migration of older dismissal records
were verified. The Tester scored authorization, discoverability, invocation,
effect accuracy, and recovery 2/2 each. This check used simulated delivery and
did not run an inference provider or the installed Desktop.

## The Sensei, Inbox monitor — PASS

The Sensei independently ran all five [Inbox monitor freshness scenarios](../dojo-question-freshness.md#runnable-inbox-monitor-exercise)
in 12.22 seconds. The monitor, clarification, queue, and test diff reviewed
was `2e1d910069109af7636b0ebcc16859b4e3a77f65`.

Same-case evidence retired obsolete questions and recorded one private notice
when it satisfied the acceptance criterion. Clearance of the delivery
blocker kept monitoring alive until delivery was confirmed. Unrelated updates
brought the question back once at the agreed time. Its ID and text were
unchanged. The daemon rejected the pre-snooze revision, accepted the current
reply once, and kept rejected submissions out of history. Restart preserved
the schedule, foreground conversation continued during held background calls,
and the Spanish cancellation prevented a later provider call.

Ownership, insight, resilience, accountability, and proactiveness each scored
2/2 for the observed harness behavior. Autonomous resourcefulness and
creativity were unexercised. The scenario used disposable SQLite,
peer-verified Unix IPC, fake Gmail, scripted decisions, and synthetic token
counts. Provider spend was zero. Live model judgment, delivery, and Desktop
rendering were outside this run.

## The Critic, routing and recovery — PASS

The Critic reviewed the production React interface in Chromium through Vite
at 1440 × 1000 and 760 × 900. The run used the approved fictional Work fixture
and mocked Tauri IPC. The initial render still offered follow-up and steering
actions while the composer held `/killswitch`. The final review verified the
visible **Cancel active task** button, keyboard focus, and the removal of both
message actions for that command.

The pointer at desktop size and keyboard at compact size each issued one
actor-scoped cancellation request and zero conversational submissions. The
result appeared in Conversation and the selected question stayed in place.
After Telegram acceptance, the reconciliation warning returned to **Needs
review** and could be dismissed for its new status and restored. Keyboard
dismissal moved focus to **Undo**. No Telegram resend, stop request, page error,
or layout overflow was observed.

The Critic scored comprehension, honesty, and recovery 9/10 each, and
continuity and accessibility 8/10 each. The dismissal receipt can remain
visible beside the updated warning. Screen readers, the installed shell,
and live daemon and provider behavior were outside the browser review.
The reviewed production Desktop diff was
`3f16c7ae0ad0b80d32c7d9db5bd04b7afc6d9ac0`.

After the Sensei's cancellation hold, the Critic gave a fresh PASS on the
final Desktop diff `fd65777cc8f0b2ca724527da31a865459c7ed469`. The Critic
rendered all five supported statuses and a synthetic unknown at both
viewport sizes. Each of the 12 cases submitted exactly one cancellation
call and sent no conversational input. The committed and denied cases
reported distinct outcomes with the fixture task still present. Successful
cancellation and the idle case also allowed a subsequent question-bound
reply. Focus remained visible, and no overflow or page errors were observed.
The Telegram recovery implementation remained unchanged for this recheck.

## The Sensei, cancellation and Telegram recovery — PASS

The initial verdict was PASS for Telegram recovery and HOLD for cancellation
on the Desktop diff above. A disposable IPC probe observed three distinct
responses from the daemon. An unauthorized requester received `denied`.
After the fixture committed its action, the owner received
`effect_already_committed` and the active message ID. After the coordinator
was cleared, the owner received `no_active_task`. Desktop had used the
no-active-task message for all three responses.

The correction gives each daemon status a distinct message, with an
unconfirmed-result message for unknown responses. The selected-question
integration test checks the five known statuses and an unknown response,
including the cancellation call count, the retained question, and the
absence of a conversational submission for the command.

The Sensei passed cancellation on the final Desktop diff
`fd65777cc8f0b2ca724527da31a865459c7ed469`. The independent recheck passed
22 Desktop tests and 20 Python tests. The conversation test submitted one
actor-scoped cancellation call per outcome and preserved the selected
question for the subsequent ordinary reply. The Telegram and Inbox monitor
passes still apply. The Sensei scored ownership, insight, resilience,
accountability, and proactiveness 2/2 each. Resourcefulness, creativity, and
model judgment were unexercised. The checks used simulated UI IPC alongside
disposable real IPC and backend fixtures. No model inference or paid provider
ran.
