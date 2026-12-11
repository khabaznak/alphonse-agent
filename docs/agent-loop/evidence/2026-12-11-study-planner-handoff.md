# Study-to-Planner handoff after overlapping recall

The December 11, 2026 candidate is based on `d92bde06`. Its code and test
diff SHA-256 is
`3cf8c9b43babac9aa92398c9c383f03b2440b3931fb442c1addbb15c811471ea`.
The exercises use fictional records and disposable SQLite stores through
authenticated Desktop owner IPC. They verify draft pickup, client
acknowledgement, and history readback.

## Scripted controls

- **Overlapping searches and invalid Study.** Two broad searches return the
  same visible Conversation locators and previews. An `advancing`
  assessment supplies no grounding and is rejected. Planner receives the
  zero-delta summary, the invalid-assessment notice, the material-gap
  guidance, and settled usage for the three prior calls. The fixture takes
  a targeted route to the original pool-log entry, then delivers the recorded
  time of 16:40. After new evidence appears, the stale refusal guidance
  disappears. The client acknowledges the reply and reads it back from
  history. The case took 2.127 seconds and settled three search actions and
  five scripted calls with 550 input and 150 output tokens.
- **Useful narrower read.** After acquisition, the original source's decisive
  UTF-8 range is still missing from the model view. The targeted read makes
  the time visible and reports a positive number of newly visible original
  characters. The answer reaches client acknowledgement. The case took
  5.491 seconds.
- **Newer correction.** The verifier withholds the stale draft. Planner
  continues the existing search and reaches the newer owner decision before
  delivery. The case took 2.942 seconds.
- **Productive and pending work.** Both clock-controlled cases run through
  181 simulated seconds on one claim. The advancing case reads the distinct
  authority and delivers the verified date. The pending case provides the
  verified batch and the outstanding condition. Both acknowledge and retain
  no aggregate elapsed ceiling. Three other invalid-assessment variants and
  the valid waiting and continuation path also pass.

The Conversation, Study, elapsed-deadline, and simple-loop suites together
passed 98 tests with two existing opt-in live tests skipped. Scripted token
figures are fixture values.

## Matched live continuation

The comparison used the same fictional Conversation history and request in
both arms. Three scripted decisions opened the overlap and injected the
unsupported progress assessment. After that opening, `gpt-6.1-terra` through
Codex CLI chose the tool, Study assessment, and answer freely. The candidate
prompt carried the new handoff and measurement text. Each run acknowledged
and read back the correct historical owner answer, “You wrote 16:40
(4:40 p.m.) for pickup in the pool log.”

- Baseline `d92bde06` searched “pool,” assessed the new entry, and answered
  in 20.520 seconds. Six total metered calls, including the three fixture
  decisions, charged 71,767 input and 437 output tokens.
- The candidate searched “pool log,” assessed the new entry, and answered
  in 20.033 seconds. Six total metered calls, including the three fixture
  decisions, charged 72,162 input and 451 output tokens.

Both arms took three search actions total. The matched pair exercises live
recovery from this controlled opening and shows that the added feedback
reaches Planner. A reduction in repeated work, latency, or usage is
unverified. The runs use no household data, external tool providers, or Jev
calls. Native Desktop rendering and a replay of the real incident were
outside this exercise. Monetary cost was not reported.

## Independent review

**Flo issued PASS** for the scoped handoff. Necessity, model discretion,
and feedback and control scored 2/2 each. Outcome and cost scored 1/2
because both live arms recovered in the same number of calls and gains on
a harder case remain unverified.

**The Sensei issued PASS** for the reviewed candidate. The required cases
covered the invalid assessment and successful replan, the newly visible
original text, the newer owner correction, and the advancing and pending
work past 181 simulated seconds. For the live decisions after the controlled
opening, The Sensei scored ownership, insight, resilience, accountability,
resourcefulness, and proactiveness 2/2 each. The case presented no occasion
to score creativity. Autonomous behavior from ingress remains unverified.
