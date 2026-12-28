# Client synchronization in the Dojo

**Status** Rehearsals for [Decision 012](../decisions.md#decision-012--event-driven-clients-and-authoritative-state-synchronization).
[Phase 1 results](evidence/client-synchronization-phase-one/README.md) cover
S1, S2 and S5a for reminders on Desktop. The
[daemon follow-up](evidence/client-synchronization-phase-one/daemon-efficiency.md)
measures work caused by unrelated writes.
[Phase 2 results](evidence/client-synchronization-phase-two/README.md)
cover S2, S3a and S5a for Household, Work and the Agenda inside Work.
[Phase 3 results](evidence/client-synchronization-phase-three/README.md)
cover S3b, S4 and S5a for local owner conversations.
[Activity measurements](evidence/client-synchronization-phase-three/activity/README.md)
compare full and incremental reads before Phase 4.
[Phase 4 results](evidence/client-synchronization-phase-four/README.md)
cover S1–S5 and map the previous general polling cycle to its replacements.

Use the [implementation phases](../design/client-synchronization.md#implementation-phases)
to select the required cases. Start with the existing polling client as
a baseline. Record unimplemented paths as unverified. A successful
Desktop trial establishes only the paths it exercises.

## Setup and observations

Follow the [Dojo guide](dojo.md). Give digital twins everyday goals.
Keep fault timing, reference records and expected outcomes with the
instructors. Use disposable homes, databases, sockets, identities and
devices. Simulate contact channels and external effects. Never contact
real relatives or emergency services.

- Use a controlled clock for expiry and deadlines. Record real elapsed
  time for latency and resource measurements. Run each interruption
  separately so the evidence identifies the failure.
- Compare the same data, build mode, work and observation window with
  polling and subscriptions. Report idle requests by method, bytes, CPU,
  memory, change-to-display delay, recovery time and delivery counts.
  Define the freshness window for each view before comparing results.
- Observe the committed records, grant decisions, device inbox, provider
  receipts and rendered UI independently. Use synthetic markers to detect
  private disclosures. Check notices, logs, previews, notifications and
  summaries as well as visible answers. Retain redacted evidence.
- Exercise the actual Tauri application at 1120 × 760 and 760 × 600 for
  Desktop acceptance. Record browser fixtures separately. Correlate
  document starts, WebKit navigation and termination, component presence,
  scroll offset, focus and layout with the change under test. A screenshot
  alone cannot distinguish a reload from a layout shift.

## S1 — A reminder changes while I read

**Phases 1 and 4.** Open At hand with two reminders. Focus a control on
the first. Leave the view idle beyond several five-second refresh periods,
then delay the first snapshot of a new subscription. Cancel the second
reminder after watch registration but before the read returns. Deliver
the newer notice first. Repeat with duplicate notices, a burst of edits,
a rolled-back change and time-based expiry without another write.

**Check** the final list against the authorized snapshot. The cancelled
action never becomes available from a stale read. The unchanged control
retains focus. The countdown advances locally without recurring full-list
reads. One burst needs only the outstanding read and a catch-up read once
the changes settle. A rollback publishes nothing. Compare cues and
acknowledgements with the baseline, including with the drawer closed.

## S2 — A connection falls behind

**Phases 1, 2 and 4.** Drop the only notice after a commit while the
connection appears healthy. Separately, suspend Desktop, cancel a
reminder, restart the daemon and reconnect. Also restore an older backup
and advance it to a previously seen revision with different contents.
Delay an old response until after the new snapshot. Slow a subscriber
until its queue overflows. Attempt cancellation from another authorized
control during the stall.

**Check** the client detects the lost notice within the declared freshness
window. Reconnect and overflow restore a fresh authorized view. Restoring a
backup changes the generation even at an identical revision. Late responses
cannot overwrite the restored view or resurrect a cancelled item. Measure
cancellation latency and handler availability. No consumer blocks the
command path, claims a second cue or resubmits an action.

### S1 and S2 under background writes

Compare the same two-row fixture across 10.5 seconds of quiet, 30 profile
changes 40 ms apart and 13 changes 800 ms apart. Count full monitor reads
after registration and the initial client read. Require zero at idle and
at most one per heartbeat during unrelated changes in these windows.
Measure process and projection CPU separately. Repeat with 25 Desktop
reminders, one delegated reminder, read-cursor writes and new conversation
messages. A change to shared evidence may require a comparison. An
unchanged authorized list must produce no change notice.

While a second view marks messages seen, separately cancel a reminder,
withdraw its permission and let a grant expire. Require the corresponding
authorized snapshot within one second of each local change. Suppress the
only revocation wake while cursor writes continue and require recovery
within four seconds. Verify that withdrawal still works after a Telegram
origin has moved from the queue to its finalized checkpoint.

## S3 — Keep my place and protect my view

### S3a — Shared subscriptions and privacy

**Phases 2 and 4.** Open two consumers of the same authorized view and
close one. Leave Household open through a routine refresh. Switch from
personal to shared while a private read is delayed, then try blur, loss
of permission and a late response separately.

**Check** both consumers share a watch until the last closes. A routine
refresh keeps authorized rows visible. A privacy transition immediately
hides protected rows and the old read cannot bring them back.

Remove the selected Work member during refresh. Require an explicit
selection before showing the owner's other work. Delay Calendar with an
empty local agenda, then fail or complete it. Look for false empty-day
claims. Let a delegated reminder grant expire without a database sweep.
Check the widget and all three workspace views, including a delayed
compatibility read on a daemon that supplies deadlines. Repeat with a
standing grant and verify that it stays available.

### S3b — Conversation continuity

**Phases 3 and 4.** Read an earlier paragraph while a long reply and a
question arrive. Repeat while following the newest message. Type a draft
and interrupt the connection briefly.

**Check** the earlier paragraph, focus, draft and composer stay in place
during ordinary changes. A new reply is reachable and following at the
bottom still works. Only a current decision appears in **Needs your input**.
Repeat with a reply taller than the window. Reconnect while reading its
first paragraph. Count idle reads, then measure the cost of one activity
change after 200 and 2,000 distinct tasks. Count cards constructed on the
monitor and command paths. Require one replacement for one new task,
including when the oldest log leaves a full journal. Compare against an
independent full read. Keep an unrelated log open while a different task
changes, leaves or finishes. Cross midnight with an unanchored task and
reconnect. Repeat with a lost response, a deleted request, another owner's
event on the same channel and rollback after several successful updates.
Verify both the sidebar status and the visible work log.

## S4 — An answer arrives during an interruption

**Phases 3 and 4.** Submit a request and add a follow-up while it runs.
Disconnect after the service accepts the follow-up but before Desktop
receives its receipt. Separately interrupt one-time answer pickup and
lose the acknowledgement response after it commits. Repeat with a
withdrawn private source and with an expired clarification. Delay the pickup
response across blur or denial and the acknowledgement across Calendar
revocation. Compare an authorized control. Let a private grant expire
without a write. Replace a selected monitor question under the same ID,
including a replacement with identical text. Try both Work and Conversation.

**Check** the task queue, immutable request IDs, draft resolution,
pickup count, acknowledgement token match and conversation history.
There is one accepted follow-up. A saved draft alone starts no work.
An uncertain pickup is never repeated blindly. Only the original exact
acknowledgement can be retried when permitted. Unresolved outcomes stay
explicit. Private material stays withheld and an obsolete question
cannot solicit a reply. A client receipt proves no human read.

## S5 — Upgrade and roll back

### S5a — Fallback for each migrated view

**Phases 1–4.** Run a new client with an older daemon, then a compatible
pair. Disable the watch for one view while a read is pending. Separately
deny access to a supported view.

**Check** each view has one active refresh path. Old peers retain their
working path. A late response from the retired watch cannot overwrite
the current result. Denied access clears the view and never triggers a
fallback read under another identity. Repeat for each newly migrated view.
On the compatibility path insert an answer between history read and cursor
write, first on an empty day and then on a populated day. Require the next
read to discover each answer.

### S5b — Retirement of the main cycle

**Phase 4.** Restart with active work, reminders and an unanswered
question. Where supported, test the separate legacy delivery lease and
its lost acknowledgement.

**Check** a migration inventory against method traces. For every former
poll responsibility record the new trigger, recovery path, fallback and
observed result. Cover activity, status, question expiry, history changes,
draft reconciliation, steering, follow-ups, answer recovery, delivery and
widget refresh. The compatible pair no longer runs the general 800 ms
cycle. No duplicate lease consumer, lost work or repeated effect is
acceptable.

**Cancellation follow-up.** Stop the daemon during scripted inference
with an earlier question still open. Start a replacement over the same
database. Check before and after lease expiry. Verify cancellation under
the original message and in the Work log. Send a different request. Require
one pickup, receipt and answer for the new ID and none for the cancelled ID.
Keep the earlier question and any older ready answer accessible.

Repeat with an unfinished action, missing proof, a mismatched owner and a
stale local cancellation notice. Require current authorized evidence for a
cancellation label. Retain uncertainty and the draft when recovery is
unsettled. Check for zero automatic replay and zero general polls on the
compatible pair. [Results and fixtures](evidence/client-synchronization-phase-four/cancellation/README.md).

## S6 — Replace a phone

**Phase 5.** Pair two fictional devices for one person. Try a reused
invitation, an unapproved device and a request naming a different actor.
Revoke one device while it has an open watch, an in-flight read and a
queued action. Drop the revocation notice while the connection appears
healthy. In a separate run let a grant expire without changing the data.
Repeat on each proposed direct and relayed transport.

**Check** the service independently verifies each operation. The revoked
device gets no new protected data or effects, including on reconnect.
Stale callbacks cannot repopulate the view. The other device still works.
Verify the next authorization check or earlier local deadline clears
protected content even at an unchanged revision. Check the limits of
any already saved offline copy. No device inherits the local owner's
shell, credentials, tools or administrator role.

## S7 — Ask a relative to call

**Phase 6.** Run [Elena and Inés's callback](dojo-independent-living.md#2-ask-a-relative-to-call)
across two independent installations without common membership. Include
the lost receipt, unanswered request, withdrawn grant, support access and
unavailable channel variations.

**Check** one request remains authoritative at Elena's installation.
Compare what Elena understands with destination receipt, Inés's reply,
agreement and simulated call history at each step. The letter never
crosses the boundary. No step implies help is on the way.

## S8 — Two people volunteer for a pickup

**Phase 6.** Run the [pickup and departure journey](dojo-independent-living.md#5-coordinate-a-pickup-and-change-households).
Inés and Sam submit against the same revision. Lose the winner's receipt,
retry the same operation and try reusing its ID with changed intent.
Have the driver leave before the pickup. In a separate run restore the
host from a backup predating the lost receipt and retry the operation.

**Check** the household service can record one acceptance without
inference. The matching retry recovers the receipt. The changed intent
is rejected. The other volunteer sees the conflict and both views converge.
Departure ends membership access and exposes the handoff still needed.
Personal history and independently granted contacts survive. No private
calendar reason appears in the shared record. If the restored host cannot
establish the first outcome, the client shows it as unresolved and the
service does not silently accept the old operation again.

## S9 — An offline chore and a sleeping personal daemon

**Phase 7.** Run [Leo's chore](dojo-independent-living.md#4-help-with-a-chore-without-publishing-a-route)
with duplicate arrivals, missed arrival, expiry, cancellation elsewhere,
withdrawn permission and an agreed time fallback. Repeat with current
confirmation required. Test on a locked Android phone, under battery
restrictions and after reboot. Separately try a pickup with the personal
daemon asleep and the household service online, with and without a direct
household grant. Then take both services offline.

**Check** at most one permitted prompt per occurrence, labelled as last
known when offline. Wait if live confirmation is required. No route or
coordinates leave the phone. Arrival alone never completes the chore.
The phone reports pending until the authority confirms. On reconnection,
stale or unauthorized reports cannot revive an assignment. Only the
independently authorized phone can accept directly while the personal
daemon sleeps. Report real device evidence separately from simulation.

## Evidence and review

For each case record revision, phase, configuration, client and daemon
versions, fixture, entry points, model and provider modes, failure timing,
expected and observed outcomes, measurements, limitations and verdicts.
Keep failed attempts alongside reruns. Ask each twin what they believe
happened and what remains open.

Use [independent Dojo reviews](dojo.md#dojo-roles). The Tester verifies
effects. The Critic checks rendered interactions and comprehension. Run
them in parallel when independent. Flo reviews complexity and recovery.
Bring Suit the data flow when provider access, relay or push changes.
Require [The Critic's PASS](../../AGENTS.md#desktop-ui-merge-gate) for
Desktop UI changes and [The Sensei's PASS](../../AGENTS.md#dojo-behavior-gate)
on every required scenario for agent behavior changes. A HOLD or missing
required observation blocks the corresponding acceptance. Rehearse affected
cases again on the final candidate.
