# Owner deferral and later-wake evidence

The exercise uses a disposable Desktop owner, SQLite and authenticated
Unix-socket IPC, fake Google Calendar and Gmail, a fake Home Assistant
light and an exact public status URL. Each fresh worker checks the stored
condition and assigns one new claim when due. The evaluator changes the
status response independently, revokes Calendar while the owner waits,
and observes exactly one initial device mutation with a deliberately
lost acknowledgement. [Dojo scenario](../dojo-study-and-deferred-work.md)

## Decisions 005–008

| Decision | Verified behavior |
| --- | --- |
| 005 | A paused task keeps its work reservations, received evidence, and original limits. Sleeping time is excluded. The next due check must still fit its active budget. A rejected pause uses the normal metered model decision, and adds no source action or scheduled wake. |
| 006 | A revoked source creates a content-free withdrawal. A blocked retry remains a denied proposal. An overlong or invalid wake proposal is a recoverable no-effect refusal while ownership and evidence remain valid. An unconfirmed effect remains unconfirmed. |
| 007 | Exact task, owner, claim, authorized URL and earlier evidence are checked on wake. Each eligible wake may obtain one fresh observation for the exact saved condition. Same-wake repeats reuse checked evidence, and ordinary queries and different targets gain no new access. Stop remains tied to its selected claim. |
| 008 | Planner chooses the next authorized check. Study records whether the current condition is satisfied and leaves revoked Calendar and the unreconciled light open. Execution verifies the stored condition, writes one parked state, checks access at recovery and verifies the acknowledgement. The runtime does not interpret an old false snapshot as current or replay a mutation. |

## Independent reviews

**The Tester PASS (10/10)** at `0da5008e` verified the exact bound Web
target across three daemon processes and two new claims. Both due checks
ran once. Same-wake duplicate proposals and a mismatched target remained
fenced. A previously denied rerun and one earlier uncertain device write
survived the next pause and restart. Calendar was read once before
revocation. A user-targeted Stop left independent work intact. The older
Gmail fixture sometimes created a lease whose expiry preceded its start.
The independent real-lock control with an intact expired lease passed.
The corrected fixture now advances the clock beyond the saved deadline.

**The Critic PASS** at `0da5008e`, with the same product at
`94be10e3`. Twenty English and Spanish browser scenarios passed across
1120 × 728 and 390 × 844. The original turn and Work both showed the second
pause, and checked results retained verified inventory with the light
unconfirmed and Calendar withheld. An actual late Stop was refused while
the ready answer remained available. Scores were 9, 9, 9, 9, and 8 for
comprehension, honesty, recovery, continuity, and accessibility. Work
took 9.4–9.9 seconds to reflect a same-daemon ready update. A later
unrelated turn remained in chronological order ahead of the final answer.
Native WebKit and screen-reader speech were outside this review.

**The Sensei PASS** at `dfb71b8f) after two earlier live failures.
A model had proposed a 251-character wait condition and stopped at
the limit, and a separate live run reused a prior-wake cue after the
endpoint changed. In the final exact run the live model corrected the
injected overlong proposal to the same owner-approved time and URL. It
requested the fresh exact status read at the next wake and accepted
Study marked the endpoint and inventory satisfied. It kept Calendar
and the prior device change open. One acknowledged reply was present
after two same-token acknowledgements. Across the completed three-process
trajectory the fake Calendar made one initial read, the fake device
made one initial write, and the public endpoint returned false and true
on its two due reads.

Five signed `gpt-6-luna` calls used 160,811 input and 1,642 output tokens.
The run used seven billed setup or injected decisions and five actions.
Forty-six scripted controls passed. Ownership, insight, accountability,
resourcefulness and proactiveness scored 2, resilience scored 1, and
creativity was unexercised. Two broader exploratory runs observed
the fresh true result but exceeded their observers before delivery.
The completed receipt SHA-256 is
`cfdc9db17ac6cf19bda866579249f0fc955b247a23e15ecfaca4722d3a41fb94`.

## Integration with accepted main

The combined Desktop product passed all 469 tests and the production
build after combining the checked schedule, source withdrawal and parked
work paths. A resumed Gmail-only condition with a revoked grant now
publishes a named withdrawal without another model or Gmail call. This
early disposition applies when the saved work contains no separate
checked scope. Mixed tasks keep their independently supported work.
The combined fixture advances the clock beyond the intact persisted lease
under the real disposable daemon lock.

**The Critic integrated PASS** at `6e17c203`. All 26 rendered scenarios
passed across desktop and compact, with ten exact daemon tests and 154
Desktop tests. Fresh checked Gmail history restored one named withdrawal
and one open check on the original turn. It restored no private output
or retry. The named withdrawal and an independent schedule correction
coexisted. Checked Gmail acknowledgement retired only the matched refund
question. The retained later-wake and targeted Stop controls remained
bound to their original work. The protected exact IPC capture SHA-256 is
`a745db015b73afbab0a8e88be30d38223b53c226d45ce605b7c9e0043a3bd098`.

**The Tester integrated PASS (10/10)** at `6e17c203`. Fourteen focused
authenticated local IPC checks passed, including two independent
strengthenings. A Gmail-only paused task made one original search and
no model or provider call after revocation. Fresh checked history
retained the named open finding and no assistant result. Late pickup
rebound the claim under a real exclusive lock. An invalid defer
proposal could be corrected on the same task and left the exact
later-wake URL and original uncertain device effect fenced. Two eligible
wakes read false and true once each. Repeat acknowledgement yielded one
durable result. The original lost-acknowledgement effect was never replayed.

The final combined backend sweep passed 133 cases with eight observation
or socket timeouts while local test load was high. All eight passed in
the serial rerun on the identical product. The final 37 deferred and
systems tests and all 469 Desktop tests passed with the production build.
