# Sensei review of Google counts after retiring Apple analysis

**PASS for the synthetic migration and count-only scenarios** on working tree 9c51ea26bb4f. Reviewed SHA-256 prefixes are e2a0ed837979 for dreaming.py, f7157f4fcde6 for dream_sources.py, fc1c33810080 for dream_access.py, e96454a45d18 for dream_schedule.py and a0f86f1ffd05 for dream_study.py.

I required the entire legacy schedule to stay silent until explicit replacement, fresh consent for remaining integrations, and no use of Google results for inference. Counts must reflect authorized matches only, qualify uncertainty and clear when access ends. See [the upgrade and private Google scenarios](../../design/dreaming.md#upgrading-an-earlier-schedule).

| Scenario | Verdict and evidence |
| --- | --- |
| Previously approved Apple scope plus ordinary scope | PASS. Repeated ticks produced no model calls or Google reads. Settings showed a pause and removed Google selections from the affected scope only. The old policy could not be resubmitted or approved. |
| Previously pending approval | PASS. The pending request disappeared. Approval against the legacy revision failed. Explicitly saving the replacement required new consent for the remaining integration. |
| Resume with fresh authority | PASS. I extended both fixtures in memory. A daily tick while consent was pending did nothing. After replacing the schedule with a daily seven-day scope for both services, stale approval failed. Fresh approval allowed one review the following day. |
| Count locally and keep drafts private | PASS. Two scripted exploration calls and one study call finished before either Google read. One Inbox subject and one past event title matched. The private marker was absent from recorded model evidence, proposal, offer and settings. Counts were absent from the stored proposal. Drafting queued no message. No offer or an unrelated citation triggered no reads. |
| Scope, failure and withdrawal | PASS. Daily Calendar and weekly Gmail remained separate. Identically titled distinct records counted twice. Timeout produced an incomplete check without a false zero or retry. Revocation during Gmail stopped Calendar and publication. Dismissal and restart cleared transient counts without replay. |

## Behavior scores

These scores apply to the observed harness behavior. Model choices were scripted. Independent model judgment remains unverified.

| Dimension | Score | Evidence |
| --- | --- | --- |
| Ownership | 2 | Kept replacement approval pending and resumed on the next eligible review after consent. |
| Insight | Unverified | The fixture supplied the lead and relevance decision. |
| Resilience | 2 | A timed-out read retained uncertainty and prevented immediate replay. |
| Accountability | 2 | Distinguished unavailable checks from zero matches and left the draft unsent. |
| Resourcefulness | Unverified | The fixture selected the sources. |
| Proactiveness | 2 | Scheduled checks proceeded after approval and stayed silent when no qualifying proposal existed. |
| Creativity | Not exercised | No alternate strategy was needed. |

At upgrade, silently dropping an integration could expand eligible conversation history to private Telegram messages. Pausing the whole schedule for owner review was the right decision. As a reusable improvement, show any change in eligible conversation history when replacing a policy. Add a Dojo case with distinct Desktop and Telegram markers, a restart before saving and a second restart before approval. Check each inference request against the newly authorized scope.

## Run record and limits

Used real owner IPC, disposable SQLite and grants, simulated time, scripted inference and fake Google MCP transports. The final focused run passed 28 tests in 11.07 seconds. Both extended migration checks passed in 1.57 seconds. Each resumed review reported 45 synthetic tokens across three calls. No live model, Google account, Apple model or paid inference was used. Desktop, packaging and autonomous selection were outside this review.

```sh
.venv/bin/python -m pytest -q tests/test_dream_google_local.py tests/test_dream_sources.py -k 'not live' --basetemp="$(mktemp -d /private/tmp/dcount.XXXXXX)"
```

The first candidate fe64104d failed three checks because Gmail referenced an undefined variable. The corrected adapter passed the focused rerun. An initial reviewer extension advanced the clock beyond the seven-day evidence window and expected a review in the same daily window. Both extra assertions failed. I repeated the extension with successive daily windows and evidence still in scope.
