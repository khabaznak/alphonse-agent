# Independent Phase 21 Telegram review

These disposable tests enter through the private Telegram listener and daemon with the offline scripted inference profile test/fixture/offline. The database, scheduler, grants, receipts, history and reminder widget projection are real local components. The Telegram provider and model decisions are synthetic. Five cases change the reminder grant through the Settings IPC handler over a socket pair. The same grant version must be discovered by the planner, provided on the invocation and recognized during review. Revocation must remove discovery, suppress pending delivery and reject reuse. A lost acknowledgement must never trigger another attempt. Permission and delay scenarios advance the virtual clock. No physical phone, human hearing, live inference, provider billing or rendered Desktop was exercised.

## Reproduce

Point E at this folder, PY at the installed Python executable and SRC at an isolated candidate. All three paths must be absolute. The scripts include fresh assertions and comparisons even when pytest detects a bad answer.

```sh
out=$(mktemp -d)
unzip -q "$E/../../hands-free-phase-twenty/tester/probes.zip" -d "$out/probes"
"$PY" "$E/../adapt.py" "$out/probes"
"$PY" "$E/../adapt_claims.py" "$out/probes"
cp "$E/test_operand_controls.py" "$out/probes"
cd "$out/probes"
sh "$E/run_selected.sh" "$PY" "$SRC" "$out/selected" "$E/selected.txt"
sh run.sh "$PY" "$SRC" "$out/operands/1" test_operand_controls.py || tail -22 "$out/operands/1/log"
"$PY" summarize.py "$out/operands"
"$PY" verify.py "$out/operands"
"$PY" "$E/observations.py" "$out/selected" "$out/operands"
```

The source digest in every summary covers sorted Python path names and bytes under alphonse/agent_v2, each followed by a zero byte. The traces compare order-sensitive conversation history with actual sends using recorded provider receipt IDs. They compare the remaining sends by text and count to the ledger, including the unconfirmed attempts. Transient grant versions are omitted from traces.

## Initial independent run

On e6281a83, [selected](selected.json) passed 95/95 with 382 scripted decisions, 110 replies, three accepted alerts and two unconfirmed alerts. This subset includes all 14 prior failures, all 44 independent-answer and 36 timing checks, 20 ordinary parity cases, five grant cases and eight delayed intervals. The longest of the four pytest shards took 25.72 seconds. [Traces](selected-trace.json) retain provider outcomes.

The [extra operand tests](operands.json) passed 6/11 with 44 scripted decisions and 11 matching replies in history in 5.75 seconds. The five failures are visible in the [traces](operands-trace.json). The harness withheld two valid answers for a Spanish evening period and a decimal duration. It published incorrect times when both readers converted the evening period to morning, a spelled clock to the wrong half day, or a spelled duration to 80 minutes instead of 20. These are controlled faults or explicit extractions, not model accuracy measurements.

## Revised candidate

The [95-case recheck](selected-final.json) passed on 52632c6b with identical role, state, alert and commit counts. The [eleven timing controls](operands-final.json) passed nine and retained the two deliberately correlated spoken-number failures. See [standard traces](selected-final-trace.json), [new timing traces](operands-final-trace.json) and [independent verdict](VERDICT.md). This rerun overlapped other work. Durations measure test harness time under load. Scripted token figures are synthetic. The [offline verifier](audit.py) checks the matching summaries and traces.
