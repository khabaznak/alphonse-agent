# Managed reminders and response time

[Milestone 19](https://github.com/khabaznak/alphonse-agent/issues/468) · [Qualification](https://github.com/khabaznak/alphonse-agent/issues/473) · [Baseline](dojo-hands-free-phase-two.md)

December 26, 2026. Phase three added an explicit management permission and shortened two decision paths. The [timed rehearsals](dojo-hands-free-phase-three-results.md) record the subsequent real-model run and final instructor reviews. The initial checks below used fictional data, scripted decisions and a simulated private Telegram client. No household permission, provider or destination changed.

## What changed

The [permission guide](dojo-reminder-delegation.md) describes the additional checkbox for one activity or a standing grant. The owner can leave it off. Existing grants stay creation-only. Replacing a grant cancels its unsent proactive checks and starts a new permission version. An explicitly requested reminder remains independent.

A current direct update can support changing a pending check that Alphonse created under the exact managed permission in the same private chat. The model proposes an operation and a separate review checks whether the latest progress warrants that particular change. Partial completion should preserve unfinished work. Retirement requires the entire check to be obsolete. Unclear intent should leave the alert intact. The host checks identity, origin, timing, grant version, expiry, competing commitments, cancellation and delivery status again when writing.

A revision cancels the original row and creates one replacement with a new identity in the same transaction. The receipt links them, preserving the original evidence and preventing the old send from starting. An attempt already started cannot be replaced or discarded. The existing worker rechecks authority and sends without inference. A failed review leaves the original untouched. Recovery can report that it remains active only after rechecking the exact pending item.

Telegram forwards, relays and messages with block quotation entities in the text or caption cannot initiate scheduling. Plain text loses the original entity offsets. This conservative choice also applies to a message that mixes a block quote with a genuine new instruction. Send that instruction separately. A direct voice note can provide progress within the grant. Its recording reference binds the review to the original note.

## Initial latency hypotheses

| Case | Phase two observation | Phase three scripted control |
| --- | --- | --- |
| Ambiguous follow-up | 28.28 s, five calls including three history lookups | Two calls can produce a reviewed question when the relevant alternatives are already visible. |
| Explicit cancellation | 22.3 s from request to confirmation | A current same-chat ID allows three calls for proposal, scope review and answer. The list-first path took four in the scripted control. |

The [follow-up analysis](dojo-followup-latency.md) explains how an explicitly requested neighboring update reaches the planner in the same read. Withdrawal of the underlying message still blocks delivery. Direct cancellation uses an exact same-chat snapshot before review and validates it again at commit. The authorization review stays in both paths. The table describes the work that could be saved before the timed retry.

## Initial independent checks before the timed retry

The combined local Python run passed 210 checks in 58.76 seconds. This is test suite duration. Inference and Telegram were simulated. Independent runs overlap with this total.

- **Tester PASS 9/10 for mechanics.** The Tester reproduced a quoted completion cancelling a check. After the fix, both Telegram quote formats in text and voice captions preserved the original and allowed one send. Ordinary emphasis still worked. The Tester also exercised a revision followed by retirement, revocation during review and personal reminders. A missing notice on review failure cost one recovery point. A subsequent daemon regression test verified the new notice and one original send.
- **Flo HOLD 6/8 for broader behavior.** Necessity and model discretion scored two apiece. Feedback and cost scored one apiece. The reviewed shortcuts preserve decision authority. Recheck a changed commitment during review, a cancellation near dispatch, crowded lists and an unrelated neighbor next to a correction. The general schedule listing still cannot recover more than 100 entries by target.
- **Sensei HOLD.** The independent rerun passed 48 scripted checks. The model must still choose among revision, retirement and leaving an alert alone. The observer now measures cooling from the update, records original and replacement delivery separately and watches a cancellation past the actual saved due time.
- **Critic HOLD.** Eight form tests passed. The Critic exercised the standalone synthetic fixture in JSDOM and verified the default, resets, activity and standing choices, replacement warning, cancellation, pause and revocation. Real layout at 1280×900 and 760×600 remains unverified. The fixture bundle digest was `306ca415a9039fcc1a40cc1d26c6abd43c0e5eac6bdaa162af468ab79c386442`.

Automatic approval review timed out before the configured-model batches, broader socket-based suite and rendered Playwright review launched. Four local checks involving crash recovery and media could not bind IPC sockets. A separate agent reported eleven blocked long-source and checkpoint checks. The browser also declined local file navigation. The full Desktop suite passed 625 tests in 86 files. Two tests initially observed unfinished attachments. They now wait for the attachment state. Type checking and the production build passed with a large chunk warning.

## Reproduction

The Python digest is `65f65e4418688cf5c8713980f8209277753b845f3ef5df53feaefa4f4045bd36` and the Desktop source digest is `b93586db6fc0e15fbce016bb6408e583ce432739fd172b56183ef869ee188257`, using the phase one method. The [scripted observer tests](../../tests/test_dojo_managed_reminders.py) deliberately shorten the interval and must flag the too-early projector check. Other targeted checks include [management transactions](../../tests/test_owner_reminder_management.py), [the daemon](../../tests/test_owner_telegram_reminders.py) and [follow-ups](../../tests/test_owner_live_followup.py).

Run the following with an approved inference account, a fresh output directory, the recorded source revision and local socket access. Keep the fixture's simulated transport. For comparable timings, run cases sequentially and record all attempts.

```sh
for scenario in checking dinner delayed exhibition handoff
do
  .venv/bin/python -m alphonse.agent_v2.evaluation.dojo_hands_free "$OUT/$scenario.jsonl" \
    --case "$scenario" --revision "$REVISION" --model "$MODEL"
done
for scenario in revision retirement create_only complete late_cancel declined partial unchanged unconfirmed delegated
do
  .venv/bin/python -m alphonse.agent_v2.evaluation.dojo_telegram_reminder \
    --journal "$OUT/$scenario.jsonl" --case "$scenario" --model "$MODEL"
done
```

Compare retirement and creation-only with identical progress. For revision check the actual sent words, one remaining item, the full cooling minute and no old send. For a late cancellation, compare the ledger and send times with the response before judging its accuracy. Record incomplete runs separately. Recheck the earlier planning windows and hidden corrections alongside calls, tokens and ingress-to-acknowledgement times. Do not infer phone receipt or human listening comprehension from a simulated send.
