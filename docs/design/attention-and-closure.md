# Designing for attention and closure

**Alphonse should reduce the number of things a person has to remember.
Every request for attention should have a meaningful path to closure.**

This [design principle](../philosophy.md#respect-peoples-attention) applies
to conversation, Desktop, task recovery, integrations and optional Dreaming.
[Issue #446](https://github.com/khabaznak/alphonse-agent/issues/446) tracks
implementation and verification. The examples below describe intended behavior.

## Decide whether to interrupt

| Situation | What Alphonse should do |
| --- | --- |
| A safe, authorized repair is available and its result can be checked | Carry it out, verify the result and keep a record. Explain any remaining impact. |
| A decision unlocks the next step | Ask the person who can decide. Explain the consequences of acting or waiting. Keep the request in **Needs your input** only while the answer can still help. |
| A connection failure threatens future work | Name the affected work and offer a specific way to reconnect or make another arrangement. Keep the connection's actual status visible. |
| A past event has no continuing risk or useful next step | Keep it in searchable history without a persistent warning. Age alone cannot establish that the risk has passed. |
| Someone has dismissed a warning | Remember their choice. Give them a way to undo it or restore the warning from history. |
| New evidence changes the risk or a new occurrence needs attention | Explain what changed and why it matters now. Refreshing the screen or restarting the app changes neither. |

## Separate attention from outcomes

Track three questions independently. What can Alphonse verify about the
event? What work or risk remains? Has this person finished reviewing it?

For example, a reminder was due on Tuesday. Alphonse knows a worker picked
it up. There is no evidence that Telegram accepted a message. A useful
review could say

> I can’t confirm whether Tuesday’s reminder reached Telegram. You can
> dismiss this warning and keep the record. Dismissing it won’t send,
> cancel or reschedule anything.

Offer **Dismiss warning** even when changing the original record is unsafe.
Keep technical references, duplicate timestamps and worker events under
**Details**. Closing the panel simply leaves the review. If creating another
reminder is safe, offer a separate draft with a new date, destination and
explicit confirmation. Never replay the uncertain attempt.

Check what the person sees when they return. Removing a badge still
leaves work for them if every old notice fills the review again. Show
current decisions first and keep history closed until requested. Let
the person clear older records individually or together, even when the
underlying record is protected. Make clearing reversible and keep active
warnings out of that group.

Remember dismissal for that person, occurrence and risk. Once saved, remove
the demand for attention everywhere it appears. Keep uncertainty visible
in history. A dismissal cannot grant permission, answer a pending question,
mark a task complete or certify delivery. If saving fails, say so and give
the person a way to try again.

When asked directly, Alphonse can still explain what happened. Dreaming
should respect the same choice and the person's consent. It should avoid
repackaging a dismissed warning as another suggestion. Dismissing a
suggestion applies to that suggestion alone.

## Review the whole experience

Use a disposable household in the [Dojo](../agent-loop/dojo.md). Ask a
person to finish reviewing two uncertain reminders and return the next day.

- Can they tell what is known, what is at stake and whether they need to act?
- After dismissing one warning and then the other, do all counts and labels
  agree? Does the result survive a restart and stay private to that person?
- Can they find the original evidence, undo a dismissal and restore a warning
  later? Did the underlying work and delivery history stay intact?
- Does a new risk surface with a clear reason while old warnings stay quiet?
- Does a genuine pending decision remain available even when a related
  warning has been dismissed?
- With one active warning and a backlog of protected notices and paused
  schedules, can they clear the backlog in one step, see the warning,
  then come back tomorrow to a quiet list after dismissing it?
