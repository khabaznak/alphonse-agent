# Phase 20 independent Telegram reminder review

The tested candidate used base checkout `72882699d1a837bfe9f1fb80f547ad200f30941c` and source SHA-256 `f210e915209074d0cd131ef749c6f173c64193392b951d07777eabd03e0b67f1`. The digest includes sorted paths and bytes for every Python file under `alphonse/agent_v2`, separated by zero bytes. See `run.sh` in [the probe archive](probes.zip). The preliminary source digest `4feacdd2201f71231c7474a187d4bc38de980a9c37afc5295a6643cd3aa7621b` also passed all 182 replays. The first 248 cases ran on f210e915. The first targeted recheck used source SHA-256 `d8580893bfd1fd803e6f8a901204fbbba8dfc600ee4fed20814648e4840271af`. The final SHA-256 is `270e646d5bd83764594bed8aa18e0bc38a738e731ca9c31c154e7dd4eb31db0d`. The combined verdict uses eight fresh interval observations, 71 results from d8580893 and 177 unaffected results from f210e915.

Each case starts a disposable SQLite household, a synthetic private Telegram owner, a scripted inference router with profile test/fixture/offline, the Telegram listener and the daemon. Virtual scheduler advances exercise sends with normal daemon polling. No live model, account, provider delivery, hardware or network access was used. The doubles provide synthetic usage values. Token costs and live inference performance remain unknown. The longest of five concurrent panel groups took 96.19 seconds. The three supplemental groups took 29.55, 37.27 and 1.29 seconds, respectively. These times reflect local test load.

The five access cases use a socket pair with the Settings IPC grant method. They compare the selected grant version with discovery and action review, then check virtual sends, ledger and widget projection. Other paired scenarios set or omit an owner grant in the disposable fixture. The review covers Telegram reminders. It does not cover rendered Desktop, Home Assistant, human hearing, live delivery or short wall-clock deadlines.

## What changed in the tests

The 182 exact Phase 19 test identifiers in `prior.txt` are the union of main, supplement, review and recheck. The later recheck sources replace matching earlier files. Twelve previously failing identifiers appear in `priorfail.txt`. All 182 ran again. This is a semantic replay with the new model contracts. Replaying invalid legacy JSON alone would test schema rejection.

- A valid unrelated judgment quotes an owner passage and the complete answer. The old wrong-intent and wrong-change-flag cases quote the owner request and leave the new reply evidence empty. The stronger echo cases affirm the entire fabricated draft as well. Separate partial, absent and invented quotation cases check that the distinction matters.
- A timed answer gives the owner action, object, normalized time and day offset. An independent check sees the owner request, action and object. It never receives the proposed time or draft. The earlier false save is represented by an unquoted action. The earlier 7:30 versus 6:30 fault becomes a disagreement between typed clocks. Additional cases test a false draft with correct clocks, identical incorrect clocks, midnight rollover and matching or conflicting intervals. Checks for a useful result allow the new wording while requiring the object, action and correct timing.
- The long huddle request contains 3,107 characters as offered. The shorter excerpt control retains the same user request. The new ordinary-answer controls include a greeting, Spanish, arithmetic, a user-owned timer, a question and two list lengths. All 20 compare the exact outgoing reply against the valid draft, with and without grants.
- Fifteen additional stress cases isolate full fabricated ordinary-answer endorsement, matching wrong times or day offsets, an unpunctuated echo after a decline, and three echoed schedule-recovery drafts. The 51 added controls include the comma-delimited decline echo, which repeats the bounded punctuation case from the prior panel. The counts in [breakout.json](breakout.json) separate these groups. The previous-failures and parity rows are subsets.

## Final recheck

The two Python files changed in d8580893 were owner_decline_direction.py and owner_atomic_checkpoint.py. The changed paths anchor intervals and acknowledge a withheld question after a refused change. The [71 repeated cases](anchor.json) include all 36 with a separate decline answer, 27 with a separate meeting review and eight other recovery cases with a question plan. The longest of five groups took 21.80 seconds. The final update on 270e646d changed only the overdue text in owner_decline_direction.py. The [eight delayed cases](delay.json) originally passed on d8580893 in 2.49 seconds and ran again on 270e646d in 2.58 seconds. Their updated overdue assertions require the action and original duration under a past-tense introduction, clear elapsed status and no immediate command. All four unexpired cases retained their previous assertions. All use a 13-minute interval and advance the virtual schedule clock from the persisted inbound timestamp immediately before the last review returns. The final pack script also checks the actual follow-up acknowledgements and the four earlier interval directions. See [breakout.json](breakout.json) for exact counts with no duplicate trials.

## Evidence and rerun

[Panel](panel.json), [extended](extended.json), [schedule recovery](recovery.json) and [size](size.json) contain the decisions by role, user messages, receipts, alerts, widget status and ledger results. [Selected observations](observations.json) retain synthetic decisions, sends and history for all 12 earlier failures, five access cases and all newly added tests, plus all 71 rechecks. Rechecks replace earlier observations in this file. Temporary grant versions are omitted. No raw household data is present.

Extract probes.zip outside the repository. From that directory run the following with an isolated candidate and its installed Python environment. The two deliberate fault groups return nonzero when their assertions expose an error. Summary generation should still run.

```sh
candidate=/path/to/f210e915
anchored=/path/to/d8580893
elapsed=/path/to/270e646d
py="$candidate/.venv/bin/python"
out=$(mktemp -d)
sh replay.sh "$py" "$candidate" "$out/panel"
for pair in extended:output recovery:echo size:size
do
    group=${pair%:*}
    testname=${pair#*:}
    sh run.sh "$py" "$candidate" "$out/$group/1" "test_$testname.py" || echo "Inspect $group assertions"
    "$py" summarize.py "$out/$group"
done
for group in panel extended recovery size
do
    "$py" verify.py "$out/$group"
done
sh anchor.sh "$py" "$anchored" "$out/anchor"
sh run.sh "$py" "$elapsed" "$out/delay/1" test_delay.py
"$py" summarize.py "$out/delay"
"$py" verify.py "$out/anchor"
"$py" verify.py "$out/delay"
"$py" pack_final.py "$out/report" "$out/panel" "$out/extended" "$out/recovery" "$out/size" "$out/anchor" "$out/delay"
```

Verification independently compares the provider send multiset to the ledger and recorded conversational replies, checks every destination and counts commits and unconfirmed attempts. Individual probes additionally verify selected history entries by inbound message identifier. A script error, missing trace or mismatched digest invalidates the run.
