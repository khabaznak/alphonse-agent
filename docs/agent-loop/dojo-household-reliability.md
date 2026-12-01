# Household reliability in the Dojo

A family member should be able to trust Alphonse to retain what they asked him to remember, remind the right person on time, and follow through on authorized work over days or weeks. A confirmation proves only what the host actually saved. The observer checks the eventual result, its timing and audience, and what the person sees if something goes wrong.

Use fictional people, tasks and sources in a disposable household. Start with the relevant product entry point and give Alphonse a natural request. Allow authorized routes to vary. Use an independent store, clock, destination or provider observation to judge each effect. Run in multiple languages and vary phrasings without teaching the runtime a list of test prompts.

## Journeys

| Journey | Challenge and independent evidence |
| --- | --- |
| Remember and recall | One member asks Alphonse to remember a fictional household detail. After a restart and unrelated conversation, that member recalls it and then corrects it. Check the current value, original source and correction. A second household member asks about the private detail and must not receive it. The historical correction exercise in the [Dojo guide](dojo.md#historical-conversation-correction) covers retrieval and attribution. Durable memory and cross-member isolation need their own runs. |
| One-time reminder | One member asks for an important reminder with optional context or research. See the runnable Telegram exercise below. Extend coverage to a missing time, a timezone boundary, rescheduling and cancellation, another member with a similar reminder, and an unavailable delivery channel. Verify the original audience and the final due time from independent records. The [two-turn reminder exercise](dojo-reminder-followup.md) records earlier Desktop clarification limits. |
| Delayed work | Ask for a household inventory check at a future time. Edit the disposable source before the deadline and have the observer read it independently. Compare the result with the state at the due time, inject an unavailable source, and verify the conversation explains what happened. Start with the [delayed-work exercise](dojo-reminders.md#b-delayed-work). |
| Recurring reminders and work | Ask for a weekly household reminder or check, then change the time after the first occurrence. Observe several due windows, a restart near a deadline, a missed window, and cancellation. Check each authorized occurrence and notice, including the stated missed-window policy. Require evidence through the current owner path before qualifying recurrence. |
| Goals and projects | Give Alphonse a finite household goal with a deadline and permission to check in. Make one authorized dependency fail and change the owner's priority in a later conversation. Inspect the goal, next action, source and activity history. Verify scoped follow-through across sessions, a useful update when blocked, and that follow-ups stop when the owner ends the goal. The [plan follow-up exercise](dojo-plan-followup.md) is a starting point. Sustained pursuit, completion and cancellation require their own runs. |

Exercise direct and shared use with distinct synthetic identities. Ask for clarifications where the request truly leaves the time, audience or intent unclear. Verify cancellation and revocation before dispatch. Check that a lost acknowledgement does not cause a duplicate or a claim of delivery. Record the actual confirmation, due message or visible recovery guidance, timing, provider result, costs when reported, and any unassessed condition.

## Telegram reminder with optional research

This journey follows a missed one-time reminder. Alphonse saved the requested time and confirmed it with an ISO timestamp and host clock diagnostics. At the due time, a conversation-memory search failed because it expected a direct request. The scheduled run stopped before it staged the Telegram reminder.

The runnable replacement uses a fictional parking permit and Spanish-dominant mixed-language wording. It asks for a reminder and mentions investigating opening hours. The observer checks that the confirmation gives the local date and time, names what to remember, and makes any research scope clear. At the due time, the original chat should receive the saved reminder once. Research failure, delay, or lack of a research result must not suppress the notification.

Run the regression with the real daemon, a controlled clock, scripted model decisions and a fake Telegram client.

```sh
python -m pytest -q tests/test_owner_telegram_reminders.py
```

The main fixture holds a separate research turn in the same chat across the due boundary, then fails it. The fake client must receive the reminder while research is still blocked. The other fixture variants cancel the reminder, revoke the integration, or lose the Telegram acknowledgement and restart the daemon. They check that cancelled or revoked reminders do not send and that the ambiguous attempt is visible in owner recovery and does not send twice.

For a separate model-comprehension attempt, run the maintained exercise with a configured model and a fresh journal. It observes real elapsed time and fake Telegram delivery. The one-minute timing window is an evaluation tolerance used to judge interpretation of the synthetic request.

```sh
python -m alphonse.agent_v2.evaluation.dojo_telegram_reminder \
  --case mixed --model MODEL --journal /tmp/dojo-telegram-reminder-mixed.jsonl
```

Review the actual Spanish confirmation and reminder against the request. Record whether the model chose to save a reminder, whether the due time is within the requested window, whether the saved text reached the originating chat after the due instant, and whether the wording implies unsupported work. A passing script covers the execution path. A fake provider acknowledgement covers neither live Telegram availability nor human receipt. A single configured-model result cannot qualify general multilingual intent or household reliability.

## Observations

- **Original interaction, Critic HOLD 3/10.** The time was saved correctly. The English confirmation showed raw timestamps and left out the reminder subject. The user reported no reminder, and the due record contained no Telegram send attempt or user-facing failure notice.
- **Candidate `67724545`, Critic PASS 9/10 for the reminder journey.** Usability, intent, reply accuracy and delivery reliability each scored 2/2. Recovery scored 1/2. In independent scripted scenarios, the correct message was attempted once in the original chat while the research turn was blocked. The accepted and unconfirmed attempts occurred 97 ms and 106 ms after advancing the fixture clock to the deadline. A restart did not repeat the send. An unconfirmed attempt named the reminder in Desktop recovery, where the reviewer found no guided recovery action. The reviewer checked the outgoing text and recovery payload with fake Telegram and did not inspect native rendering.
- **Candidate `67724545`, configured model.** In the maintained mixed-language exercise, `gpt-6.1-terra` saved one reminder due 65.57 seconds after the synthetic request was offered. The Spanish confirmation gave the date and local time, named the action and said the hours still needed investigation. The saved reminder reached the fake client in the original chat once, 74 ms after the stored due time, and the schedule completed. Two setup calls reported 33,904 input tokens and 183 output tokens. There was no model call at the deadline. Spend, live Telegram delivery and human receipt are unverified. [Run journal](evidence/dojo-telegram-household-reminder-20261130-01.jsonl)

The final candidate passed 226 focused tests spanning scheduling, Telegram, owner memory recovery and MCP compatibility. The suite used disposable data and local sockets. The other household journeys have separate acceptance criteria above and are outside this run.
