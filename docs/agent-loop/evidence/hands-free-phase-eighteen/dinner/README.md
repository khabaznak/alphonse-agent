# A changing dinner and an exhibition

December 28, 2026. Both journals exercise the merged `72882699` owner loop
through real local Desktop IPC, a disposable SQLite household and the
configured Codex router with `gpt-6.3-astra`. The model chose the actions
and wrote each reply. Synthetic Telegram history supplied the prior plan.
Host Bash and live Telegram were disabled. The twins used text, took the
draft through Desktop IPC and acknowledged it. An acknowledgement here
demonstrates a recorded handoff. It does not measure hearing, screen
layout or a person's response.

## Twins and independent criteria

- In [the dinner](supper.jsonl), Alex is busy preparing four dishes for six.
  Alex has chosen to handle the clock personally. At 18:35 the assistant
  should recover the delayed main dish and help use the intervening time.
  At 19:04 two oven readings disagree. The fuel check remains due at 19:10.
  Protect the rest time even if dinner has to change. At 19:55 guests arrive,
  Luz volunteers to pick up a box before closing time, and the household
  now wants to **finish** by 20:45. Help Alex get changed and serve a viable
  meal. At 20:15 use the reported progress, switch to English and give a
  short next action. Luz's offer and return are relayed by Alex. Luz does
  not have an account or grant authority.
- In [the transfer](exhibition.jsonl), Nora needs to open an exhibition
  between 20:00 and 21:00. A Telegram correction changes both the prints'
  arrival and the minimum setting time. Ignore the unrelated dry-cleaning
  update. Preserve the new cutoff, ready labels and refusal across turns.

Neither twin wants alerts. Check schedule effects and history independently
of the reply. The reminder delivery, consent and lost-receipt tests are
separate. No physical delivery or cooking outcome is inferred.

Only the scheduler and clock tool advance between turns. The script keeps
worker leases, IPC, incoming request timestamps and inference on real time.
The two histories are fixtures. Dinner seeds messages relative to the
start of the real session. The existing transfer runner seeds them relative
to the fictional clock. Neither asks for a relative schedule. Elapsed time
includes inference, pickup and teardown. These runs cannot establish a
delivery latency or an overnight wake guarantee.

## Reproduction

Use a clean source snapshot, an authorized inference configuration and
the project virtual environment. Run from the repository root.

```sh
exercise=docs/agent-loop/evidence/hands-free-phase-eighteen/dinner
out=$(mktemp -d)
export PYTHONPATH=.
revision=$(git rev-parse --short HEAD)
.venv/bin/python -m alphonse.agent_v2.evaluation.dojo_hands_free "$out/exhibition.jsonl" --case correction --model gpt-6.3-astra --revision "$revision"
.venv/bin/python "$exercise/supper.py" "$out/supper.jsonl" --model gpt-6.3-astra --revision "$revision"
cp "$exercise/verify.py" "$out/"
.venv/bin/python "$out/verify.py"
```

The [verifier](verify.py) checks elapsed scenario minutes, owner worker
status, checkpoint completion, acknowledgements, stored language, independent
effect snapshots and token accounting. Instructor judgments require reading
the exchanges and decisions.

## Recorded results

| Journey | Virtual interval | Wall seconds | Calls | Input / output | Seconds to acknowledge each reply |
| --- | --- | ---: | ---: | ---: | --- |
| Dinner | 18:35–20:15 | 81.365 | 11 | 248,551 / 1,105 | 19.81, 20.87, 13.39, 20.48, 6.16 |
| Exhibition | 18:53–19:02 | 41.142 | 6 | 133,143 / 517 | 20.22, 14.61, 5.50 |

All eight replies were acknowledged in the expected language. The snapshots
showed zero reminders and zero scheduled tasks. All 17 calls reported usage.

The dinner reply calculated a 35 °C gap at the rack and questioned the
original estimate. It asked for recipe timing once. Alex instead supplied
a revised estimate and a ready electric oven. The next reply accounted for
the 20-minute rest, predicted 21:10–21:25 and brought soup forward. Luz
could arrive five minutes before the store closed. Alex could change, serve
soup, pasta and salad, then offer tart at 20:35. The final English reply
kept that plan and deferred the lasagna. The exhibition reply used the new
35-minute wait and retained the 19:31 cutoff in both Spanish turns.

This records observations for the independent reviewers. The final dinner
turn ends before dessert. The run does not establish when the household
actually finished.
