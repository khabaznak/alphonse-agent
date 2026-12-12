# Private calendar coverage on December 12, 2026

The [agenda tool](../../../../alphonse/agent_v2/core/intelligence/simple_loop/owner_calendar.py)
describes one private window per answer. Absolute bounds use whole seconds, an explicit offset
and an exclusive end. The host checks the elapsed span after applying offsets. The existing
limits remain 32 elapsed days or 1–31 relative local days. The description leaves the choice
of dates to the model.

## Desktop owner exercise

The [scripted exercise](../../../../tests/test_owner_calendar.py) uses a temporary database,
an owner daemon and a local IPC socket. OAuth, Google Calendar and model decisions are
simulated. The calendar fixture filters events by the actual request timestamps. Its first
appointment has fractional seconds, and the second begins at midnight UTC on day 33.

| Owner action | Independent observations |
| --- | --- |
| Request January 1 through February 2, 2027 inclusive in UTC | One provider read ended at February 2 at 00:00 UTC, exclusive. The private text said “Only this window was checked.” The card title was “Jan 1–Feb 1 schedule”. Only the first appointment appeared. |
| Ask separately in Spanish for February 2 | With the original grant, a second read covered February 2 exactly and returned the second appointment in both the private text and card. |
| Revoke after acknowledging the first read, reload history, then ask for February 2 | The first appointment disappeared from verified history. The follow-up requested access. There was no second provider call or private card. |

Both runs exercised pickup and acknowledgement. Neither event title appeared in model
prompts or ordinary conversation history. Separate checks covered revocation during reads
and pickup, provider pagination, offset differences, and rejection of nonzero fractional
query bounds and a 32-day span plus one second.

**Open limitation.** The private text explicitly limits coverage. The card shows the actual
dates without a separate warning that the original request extended further. A provider
response can be complete for the requested tool window while the owner still has dates
outstanding. A single answer covering all 33 days remains unverified. This exercise checked
the IPC payload, without rendering Desktop or testing either live model's decisions.

## Reproduction

Base revision `ad8b5ae8c595`, with working-tree changes. The two new IPC cases made three
simulated calendar calls in total. No paid inference or live Google requests were used.
The final run passed all 81 tests in 33.50 seconds. Earlier attempts were blocked by
local socket permissions and a transient circular import during concurrent edits.
The rerun used local socket access after the import was fixed.

```sh
.venv/bin/python -m pytest -q tests/test_owner_calendar.py tests/test_calendar_acquisition.py tests/test_owner_gmail.py --tb=short --basetemp="$(mktemp -d /tmp/pca.XXXXXX)"
```
