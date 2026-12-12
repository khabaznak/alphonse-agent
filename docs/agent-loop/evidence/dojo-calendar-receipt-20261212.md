# Calendar review acknowledgment from a verified receipt

[Issue #374](https://github.com/khabaznak/alphonse-agent/issues/374) · December 12, 2026

The Calendar Dojo used the authenticated Desktop owner socket, a disposable
SQLite database, a scripted Planner, and simulated Google Calendar and OAuth.
The fictional owner asked for the location of one existing event to change to
Workshop B. The Google fixture recorded each list, read, and update request.

## Baseline and candidate

On baseline `1ca2819661085cebc0b842376083cf968da13dbe`, the tool listed and
read the exact event and prepared a review. The scripted inference service
then failed on the next call. Desktop returned a failed turn, with two model
calls total, one during preparation and one after the receipt. Google received
zero writes.

The candidate delivered the existing acknowledgment with email and event
details withheld from Planner. It made one opening model call (100 input and
20 output tokens in the scripted fixture), zero model calls after the receipt,
and zero Google writes before approval. The provider trace was one event list
and one event read. Desktop could open the same review above the composer.
Repeat pickup was refused, repeat acknowledgment returned the same status,
and the conversation contained one assistant reply.

## Controls

- The fixture stopped the daemon, advanced the replacement clock past the
  authentic lease while the review was still valid, and rebuilt the Calendar
  service. Desktop recovered the same pending review and acknowledged it
  once. Its explicit approval dispatched one update and verified the changed
  location. The same approval token could not be used again.
- Calendar cancellation, expiration, an origin mismatch, and grant revocation
  withheld the review-ready acknowledgment before pickup. Revocation after
  pickup blocked acknowledgment and the draft was absent from history.
- Explicit approval before pickup still worked and produced the verified write
  receipt. Desktop withheld the earlier review-ready message because the
  review was already consumed.
- Existing invitation approval and confirmed-write controls distinguish the
  pending proposal, the exact notification approval, and provider readback.

The proof covers the scripted owner ingress, checkpoint, pickup, and history
paths with synthetic data. No configured inference or actual Calendar service
was contacted. The initial baseline comparison injected an inference outage
and reached the expected regression. No tool or model retry was used to
recover the candidate acknowledgment.
