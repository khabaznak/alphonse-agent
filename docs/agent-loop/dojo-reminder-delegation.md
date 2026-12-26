# Private Telegram reminder delegation

Milestone 19 work on #470, #474 and #476. Private Telegram replies and one-time alerts use existing schedules, private address authorization and the send ledger. The [Desktop widget](dojo-reminder-widget.md) displays reminders from the same records.

## What the owner can do

Open **Reminders & timers → Reminders → Proactive Telegram reminders** in Desktop. Select a linked private chat. Choose an activity and a future end time in the computer’s time zone, or explicitly choose all activities until revoked. A conversation can suggest this option. Saying yes in a chat, repeated requests and forwarded data cannot grant access.

- **Allow proactive reminders** lets Alphonse create one-time checks. Earlier permissions keep this scope.
- To let Alphonse revise or retire those checks as you report progress, select **Also let Alphonse update or cancel these reminders** and then **Allow reminders and changes**. Only pending checks created under that permission in that chat qualify. An individual reminder you explicitly requested stays separate.
- Switching between one activity and all activities clears the optional choice. Reviewing a permission shows the current scope. Each replacement requires a fresh choice and cancels the old permission’s unsent proactive checks.

An active grant lets Alphonse propose a timely check during a turn in that same chat. The existing one-time reminder tool still handles explicit requests separately. The daemon reviews the proposed check against the recorded grant, latest owner turn, recent context and existing commitments. The model judges activity fit. The host verifies the exact owner, private chat, address and credential versions, approval revision, operation and time boundaries. Activity names are data. They do not change the tool catalog or permissions.

Every new Telegram schedule goes through a scope review, including the first request from an owner with no grant history. Quoting the current request only identifies the message. For a manual action, a separate model judgment must support the owner's explicit intent and the cadence of the proposed action. For a delegated action, the host also requires the version for the current private chat. The commit checks for a changed schedule snapshot. The review adds an inference call for an ordinary one-off, with more calls if a large commitments list requires multiple batches. A due alert still needs no inference.

Pause, revoke or replace the permission to cancel pending proactive checks under its current version. Enabling it again creates a fresh version. Earlier checks do not restart. Previously requested independent reminders stay scheduled. A send already in progress may arrive. No permission lets Alphonse change the destination.

## Storage and delivery

- The local peer-authenticated IPC method `experimental_owner_reminder_grants` lists existing private destinations and accepts explicit changes with the previous version. It rejects caller-selected identities, raw addresses and stale mutations. A change and cancellation of pending delegated work share one transaction.
- Only `allow` accepts `confirm_manage`. Management requires an explicit boolean true alongside `confirm_create: true`. Missing or false leaves creation as the only permission. A pre-existing database reads as creation only. The next settings write adds the `managed` column with a zero default for earlier revisions. Revoked, expired, paused and disconnected destinations report `managed: false`.
- Consent revisions are stored in `v2_owner_reminder_grants`. The current revision is the latest for that verified destination. The one-time schedule stores its version in `origin_channel_json`, covered by the existing provenance check. The daemon verifies it again at dispatch. On the first due scan after expiry, the worker cancels unsent checks under the expired version and clears their next run. This includes drafts staged before a restart. The same guard preserves any send already started or accepted.
- No dispatch retry follows an uncertain send. Desktop recovery can now decode a Telegram schedule ID without dropping the complete list. It displays the due time and backup guidance. Dismissal and restoration affect warning visibility only. A confirmed provider response permits reconciliation without a second send. Device receipt remains unknown.

## Disposable checks

Run `python -m pytest -q tests/test_owner_reminder_grants.py tests/test_owner_telegram_reminders.py tests/test_owner_telegram_recovery_visibility.py tests/test_owner_telegram_delivery.py`. From Desktop run `npm test -- src/ownerRecovery.test.tsx src/OwnerRecoveryPanel.test.tsx src/ReminderSchedule.test.tsx src/OwnerReminders.test.tsx`.

The checks exercise authenticated local IPC, version changes, exact destination matching, expiry after restart before and after staging, acknowledgement across expiry, stale and fabricated permissions, manual one-offs with and without a standing grant, a refusal misinterpreted as a request, a simulated provider acknowledgement race, reminder delivery during other work, backup guidance, and dismissal through recovery. The model and Telegram transport are scripted. They verify mechanics only. Independently assess the rendered controls, proactive judgment, multilingual behavior, a declined offer, ambiguity and changed goals before acceptance. Use #434 for authorized live qualification.

## Remaining boundaries

The owner must open Desktop to see recovery. The existing recovery poll runs every ten seconds while connected. Owner approval is local to Desktop. The grant can cover a single named activity in a chat or all activities in that chat. The service does not infer real-world activity completion or phone receipt. Send attempts that crossed the external dispatch boundary retain their uncertain or accepted state. Existing authorizations must remain valid for any reconciliation. Inspect stale records and visibility after restart before rollout.
