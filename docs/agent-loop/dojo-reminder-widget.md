# Desktop reminder widget

Milestone 19, [#471](https://github.com/khabaznak/alphonse-agent/issues/471).

## What the owner can do

In **At hand → Add widget**, add **Reminders**. A pinned widget stays in the drawer across sessions. Removing it leaves timers and reminders running. It shows the current timer phase, local alerts and verified private Telegram checks. Times use the owner's timezone. The countdown is a view of the due time. Reaching zero alone cannot establish a send or device receipt.

- **Conversation** returns to the day of the originating message when it remains available.
- **Manage reminders** opens the existing Reminders tab, including Desktop snooze, rescheduling, recurrence and review controls. Telegram alerts can be cancelled with confirmation before dispatch. Their private destination is fixed. See [delegation controls](dojo-reminder-delegation.md) for changing permission.
- **Timers** opens the timer controls. The existing timer listener handles cues and sound. The widget never consumes a second cue.
- If Telegram delivery is uncertain, check the chat and use a backup alarm if needed. A missing acknowledgement does not trigger automatic replay.

## Integration

The local peer-authenticated `owner_reminder_snapshot` endpoint takes the active owner ID. Within a single SQLite read transaction it checks that owner again, reads open Desktop rows, verifies the Telegram schedule and destination, checks the active grant for delegated alerts, and joins the existing reply ledger. The result excludes raw addresses, provider message IDs, permission versions and acknowledgement tokens. A stopped, completed, unauthorized or replaced alert drops out of the live widget. The app stores widget placement separately from reminder content.

The visible widget refreshes at the established five-second cadence, on change notifications and on return to the app. A user switch, authority change or failed refresh clears the previous private rows. A one-second local display tick recomputes remaining time from the absolute due timestamp. Neither polling nor rendering starts a delivery. Only the existing send worker attempts Telegram delivery, which can run while Desktop is closed. Desktop timers and local alerts still need Desktop open and awake.

## Disposable verification

```sh
.venv/bin/python -m pytest -q tests/test_owner_reminder_snapshot.py tests/test_owner_reminder_grants.py tests/test_owner_telegram_reminders.py
cd desktop
./node_modules/.bin/vitest run src/{ReminderWidget,ReminderSchedule,OwnerTimers,OwnerReminders,AtHandDrawer,CoordinationWidgets,ConversationDraftSend}.test.tsx
./node_modules/.bin/tsc --noEmit
```

The first implementation run passed 32 Python checks and 81 Desktop checks. The backend checks use a real disposable queue, owner IPC socket pairs and a fake Telegram peer. Repeated snapshots before and after worker delivery produced one external attempt for each of the success and uncertain cases. The Desktop tests used simulated IPC, component rendering and clock changes. They cover authority withdrawal during a read, confirmation, changed due times and refresh after waking. The tests made no inference calls.

For rendered review start the local Desktop development server and open `/test-fixtures/hands-free.html?widget`. The fixture pins the widget for a synthetic owner, with a running timer, an uncertain Telegram send, a delegated check and a Desktop reminder. It simulates snooze and cancellation. Test at 1280×900 and 760×600. Native WebKit, operating-system sleep, device receipt and live Telegram are outside this fixture.
