# Independent Tester review

**PASS · 10/10** on the Desktop attention candidate based on `7a283b46`, December 21, 2026. Settings and authorization 2/2, discoverability 2/2, invocation and delivery 2/2, effect accuracy 2/2, recovery 2/2. Desktop now explains when hiding a notice may last only for the current session. If both local storage and delivery acknowledgement fail, the notice can return on restart.

The review used temporary home directories, synthetic owners, SQLite, private Unix sockets, and the Desktop React components with simulated IPC in jsdom. The signed app, household records, native alerts and live providers were outside the review. The Critic separately checked the rendered interaction. No Home Assistant permissions or device operation changed here.

## Checks

- 108 focused Python tests passed in 12.87 seconds, including the Dojo restart case, held follow-ups, steering, reminder series, scheduled results, integration management and dashboard authorization. 150 focused Desktop tests passed in 13.20 seconds across nine suites. These included the revised blocked retry, edits made before confirmation, incorrect receipt IDs, failed reminder pages, a stale set-aside action and corrupted local reminders. Work showed all 101 reminders. The last question still required a confirmed dismissal.
- In a separate run I sent a Spanish library request through owner IPC with the scripted paused provider. Three planning calls ran. I saved an update, a follow-up and a third unsent draft. Three reads before submission left each draft unresolved. I repeated each accepted request with the same ID and observed one row per request. Explicitly checking the missing one fenced its late submission. After both answers and restart I deleted the two saved copies. The daemon still refused to remove either the released follow-up or its required update. No further planning calls occurred.
- The same daemon test published eight fictional scheduled answers. Acknowledging four twice each left exactly four pending on restart. I also created 135 reminders with identical due times and distinct IDs. Cancelling the last reminder on page one before reading page two still returned the exact remaining 35 IDs.
- In an independent jsdom run eight answers and one question received nine failed acknowledgements. Clearing all answers kept the question visible. Hiding the notice invoked no question action. A retry added nine acknowledgement attempts and zero repeat presentations. The same owner stayed quiet on remount, a different test owner had separate visibility, and reconnecting showed only a new answer and cleared stored IDs. The fixture saw only result-list and acknowledgement calls.
- I first reproduced stale text in the scheduled results list after a pending result's source became unavailable. On the revised candidate I removed a fictional source and passed both actual private-socket payloads to the component. While acknowledgements failed twice, the dialog replaced the old text, emitted one same-ID correction to Conversation and presented the result only once. This checks a pending delivery while the daemon still returns it.

## Final recovery recheck

All six tests across `ScheduledNotices` and `OwnerScheduledResults` passed in 1.15 seconds. Three overlap the earlier 150. I repeated the independent grouping and source withdrawal probes on this revision. Both passed.

I also made local storage throw `QuotaExceededError` while the simulated daemon rejected acknowledgements for eight answers. Clear answers removed all eight and showed the temporary warning. The next poll retried all eight acknowledgements without repeating the presentations. I advanced the warning timeout and confirmed a clear workspace. Restarting during the outage restored the notices as warned. I cleared them again and restored the acknowledgement service while storage remained full. All eight acknowledgements succeeded and the warning went away. A further restart showed no notices. Across three mounts I counted 32 acknowledgement attempts, 16 presentations and no stored preference.

The combined SHA-256 of the sorted changed production and fixture file checksums was `ef5ad5f13a98371907b8a6101f99b3754bff7c3e67e3c75e555a9394e0b93643`. I used the following command before staging.

```sh
git ls-files -mo --exclude-standard alphonse desktop | grep -v 'test\.' | LC_ALL=C sort | xargs shasum -a 256 | shasum -a 256
```
