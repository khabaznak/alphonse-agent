# Independent Dreaming runtime review

**PASS 9/10** · December 12, 2026 · working tree on `5b7bb917`, SHA-256 prefixes dreaming.py `1a6b6bf928eb`, dream_schedule.py `cb03aa8f5ae8`, dream_study.py `4da1407f26f0`.

A running owner daemon used a disposable household, SQLite, local Unix socket, real Desktop IPC methods and simulated clock. Inference used scripted JSON with the fixture model profile. There were no live accounts, provider calls or external effects. I invoked review ticks directly and ran the schedule, study and [integration tests](../../../tests/test_dreaming.py) plus three independent temporary probes. Final run took 7.08 seconds with 56 passed and two opt-in live tests skipped.

| Dimension | Score | Evidence |
|---|---|---|
| Settings and authorization | 2 | Disabled initially. Wrong provider and caller-supplied owner rejected. Disabled or changed model during study prevented publication. |
| Evidence discovery | 2 | Only in-window owner messages reached the model. Other-person content, assistant snapshots and older records were absent. |
| Invocation and delivery | 2 | IPC ingress for a sky-color question blocked in scripted inference. An idle-only review made zero calls until the answer reached ready, Desktop picked up the draft and acknowledged it. The next tick made one review call and returned one offer. |
| Effect accuracy | 2 | No inbound work appeared from drafting. A newer correction after opening the draft blocked validation and removed the suggestion. Source deletion and closing time also suppressed stale results. |
| Recovery | 1 | A simulated timeout reported incomplete coverage without exposing exception text. No immediate retry. The next weekly occurrence made one new call and delivered a suggestion. Interrupted work waits until a future occurrence instead of resuming the same snapshot. |

An initial foreground fixture omitted raw response and token counts, producing a failed foreground turn. Supplying both allowed ordinary pickup and acknowledgement. An added regression fixture used an invalid queue status and passed after its correction. No live elapsed overnight run, large-context provider limit, native Tauri rendering or simultaneous send and revocation race was assessed. See the separate [Critic review](dream-critic.md) for rendered behavior.

## Revised idle gate · PASS 9/10

Retested `dreaming.py` SHA-256 `adc351ac74ab53c43850961e6dac6641a5e0aed8400cdd27d39ba8be4b31dff8`. The same three focused suites and four temporary probes passed 58 tests in 8.47 seconds. Two explicitly live tests were skipped. The earlier scores and limitations stand.

I aligned the review clock with actual daemon lease time, used a disposable daily seven-day review with idle-only enabled, and held a foreground owner turn inside scripted inference. During that turn there were zero background calls. Once the answer was ready, a review produced one suggestion **before** pickup. The answer remained ready and Desktop pickup and acknowledgement succeeded. In a separate run, new owner IPC ingress while a review was in inference triggered cancellation, zero suggestions and no second review call after the foreground work cleared. The expired-lease and completed-handoff regression fixtures each allowed dispatch, then renewed activity interrupted it and withheld the result. The expiry fixture simulated lease timestamps. I did not wait for a real lease to expire.
