# Monthly Desktop reminder rehearsal

Run on December 18, 2026 with the working tree based on `00618dc8`. SHA-256
prefixes for the tested series store, owner service and ReminderSchedule
component are `9641f6420598`, `b08b30b4cdea` and `2e585a46b36e`.
The implementation checks below are separate from the integrated Dojo
instructor verdicts.

## Owner scenario

A synthetic owner in America/Mexico_City wants to check a water filter on
day 31 at 07:00. The owner sees that shorter months are skipped, saves,
reopens Desktop and chooses the last day at 09:15 so every month qualifies.
They then cancel the series.

[The runner](rehearse.cjs) exercised the rendered Desktop shell in headless
Chrome 159.0.8154.108 at 1280 × 900 and 390 × 760. Both runs observed the
following results.

| Action | Observed evidence |
| --- | --- |
| Choose monthly | Save disabled until a day was selected and a preview was available |
| Pick 31 | Warning about short months, next Desktop date December 31, 2026 at 07:00 America/Mexico_City |
| Save and reload | Owner IPC listed a day 31 rule at 07:00 with next UTC instant 13:00 |
| Edit series | Same series, new pending ID, last day, next UTC instant 15:15 |
| Cancel and confirm | Empty Desktop list and independently queried IPC list |

No horizontal dialog overflow or page errors were observed. The first
automation attempt failed to match the Repeat label. Using the rendered
combobox role resolved that fixture error. The runner uses a real temporary
daemon, owner database and Unix socket through the existing timer bridge.
Tauri, unrelated shell data and alert sounds are simulated. No inference
service, paid model, live channel or household data was used. The exercise
does not establish native WebView behavior or human receipt.

## Other checks

- 106 tests passed in 29.21 seconds across
  [recurrence](../../../../../tests/test_desktop_reminder_series.py),
  [IPC](../../../../../tests/test_owner_desktop_reminders.py) and
  [owner conversation](../../../../../tests/test_owner_conversational_reminder.py).
  Scripted English and Spanish decisions exercised the clock, save and
  confirmation paths. This verifies the harness with supplied decisions.
  The simulated clock covered leap and ordinary February, a year boundary,
  skipped gaps and a single fold, revocation, a missed backlog, concurrent
  polling, restart, rollback and an unconfirmed historical offer.
- 37 tests passed in 0.39 seconds combining those recurrence tests with
  [recovery](../../../../../tests/test_commitment_recovery.py), including
  atomic replacement, interruption and retry. These counts overlap.
- 18 Desktop tests passed in 0.96 seconds across ReminderSchedule,
  OwnerReminders and OwnerTimers. TypeScript passed. A delayed preview
  response could not override the latest choice.

## Reproduction

Use a fresh disposable HOME and temporary directory, the repository's
installed development dependencies, an available Chrome and Playwright on
the Node module path. From the Desktop directory start
`./node_modules/.bin/vite --host 127.0.0.1 --port 14441 --strictPort`.
From the repository root run

```sh
node docs/agent-loop/evidence/commitment-recovery/monthly/rehearse.cjs "$HOME/output/playwright/monthly"
```

The runner saves preview, edit, saved and cancelled screenshots for each
viewport under the supplied directory and prints the verified UTC dates.
Stop the fixture server after review.
