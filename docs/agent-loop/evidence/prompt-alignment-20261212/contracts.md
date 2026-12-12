# Owner tool contracts on December 12, 2026

## Scope

These exercises used disposable accounts, SQLite stores and local owner daemon sockets.
Decisions and external services were simulated. The production owner worker checked
authority, recorded the results and handled pickup or delivery to test clients. All
resource totals from scripted inference are fixture values. No live model, household
data, mail account or Telegram chat was used for these checks.

## Observations

| Exercise | Independently checked outcome |
| --- | --- |
| [Argument contracts](../../../../tests/test_owner_tool_contracts.py) | Draft 2020-12 rejected schedule creation without a time, cancellation with a time or reminder, incomplete monitor starts, snooze without a return time, Inbox self-checks and web search limits of 0 or 21. Explicit and default creation, valid cross-Inbox checks and search limits of 1 and 20 passed. The Desktop reminder validator accepted a time exactly 366 days ahead and rejected one second later. |
| [Linked schedule](../../../../tests/test_dojo_owner_schedule_clarification.py) | The owner asked for one check of fictional card B-271. After an acknowledged timing question, the scripted Planner proposed the time, and review returned a status and language. Nine combinations of English, Spanish and French with short, full and natural replies produced one stored task each. French cases included a timestamp alone and English wording requesting a French confirmation. The local time, zone, original task, private history and due occurrence matched the database. Staging rolled back before actual execution. Each successful linked turn charged two actions, two model calls, 200 input tokens and 40 output tokens. |
| Linked schedule controls | A stale clock was refreshed. Stale or wrong-zone replacements could not create a task. A replaced question caused the owner worker to block with zero actions and report `reply_question_stale`. Replayed replies could not create a duplicate. Cancellation, a changed time zone and a review returning a language tag with an extra sentence each stopped the write. A separate Japanese rendering test checked the local date rollover, fractional seconds and escaped text in the neutral calendar receipt. |
| [Monitor](../../../../tests/test_dojo_owner_monitor.py) | The English refund and Spanish delivery monitors kept the requested criterion and snooze across daemon restart. The owner could still get foreground answers while the Inbox or reviewer was held. A matching resolution ended the monitor. A cleared blocker retired the question while preserving the unfinished check. Unrelated messages could not establish completion. |
| [Private Gmail](../../../../tests/test_dojo_telegram_gmail_search.py) and [MCP](../../../../tests/test_owner_mcp_conversation.py) | The Telegram catalog omitted independent checks, including on Gmail no-match refinement. Desktop kept independent checks. A simulated authorized notice supplied the exam time of 16:40. The wrong time, unrelated mail and untrusted instructions stayed out of the Telegram answer. Permission and destination changes withheld private mail. The private Telegram MCP lookup read the selected device without changing it. |
| [Scheduled Inbox count](../../../../tests/test_owner_scheduled_gmail.py) | Scheduled turns omitted independent checks. The fixture produced one read of four unread messages. Revocation before reading or before publication prevented delivery. The original run caught a missing local import during scheduled publication. Restoring the existing grant check allowed authorized results through and kept the revocation controls intact. |
| [Desktop counts](../../../../tests/test_owner_outlook.py) and [private reads](../../../../tests/test_owner_private_read_compound.py) | The selected Inbox and independent Settings tools remained available until attempted. The tool-free final step retained the option of asking a necessary question. The checks verified stored observations and withholding after access changed. |

These results establish how the host handles supplied decisions. They do not measure
whether either GPT model chooses the right operation or language without guidance.
The French confirmation uses fixed copy. Languages without a template receive a
calendar receipt with verified local time, zone and escaped original work.

## Reproduction

The first group passed 171 tests in 100.94 seconds. The second passed 74 in
71.56 seconds. A subsequent four-case schedule check passed in 4.33 seconds,
including one new malformed language case. Together they cover 246 distinct
tests. One earlier simulated Telegram revocation stopped at `started_unconfirmed`
during finalization. It passed on an isolated retry and in the combined run.
The cause of that intermittent finalization failure remains unknown.

Run from the project root with local Unix sockets available. Short temporary paths
avoid the host's socket path limit.

```sh
.venv/bin/python -m pytest -q --tb=short --basetemp="$(mktemp -d /tmp/ct.XXXXXX)" \
  tests/test_owner_tool_contracts.py \
  tests/test_dojo_owner_schedule_clarification.py \
  tests/test_dojo_telegram_gmail_search.py \
  tests/test_owner_scheduled_gmail.py \
  tests/test_owner_mcp_conversation.py::test_telegram_uses_shared_tool_access_for_lookup_and_control \
  tests/test_dojo_owner_monitor.py \
  tests/test_dojo_owner_monitor_registry.py \
  tests/test_owner_schedule_creation.py \
  tests/test_owner_conversational_schedule_cancel.py \
  tests/test_owner_telegram_reminders.py \
  tests/test_agent_v2_web_tools.py \
  tests/test_owner_web_conversation.py \
  tests/test_owner_conversational_reminder.py
.venv/bin/python -m pytest -q --tb=short --basetemp="$(mktemp -d /tmp/ct.XXXXXX)" \
  tests/test_owner_outlook.py tests/test_owner_private_read_compound.py \
  tests/test_dojo_private_gmail_web.py tests/test_owner_integration_diagnostic_replies.py
```
