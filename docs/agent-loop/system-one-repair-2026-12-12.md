# System One repair and Dojo review

12 December 2026 · [Coordinating issue #403](https://github.com/khabaznak/alphonse-agent/issues/403) · [Original evaluation](system-one-evaluation-2026-12-12.md)

## Release decision on project-check/4

**Sensei passed the required bounded judgment, evidence coverage, recovery and handoff scenarios** on the merged #412 base plus the [26 release files](evidence/system-one-repair-20261212/release.sha). Flo passed the revised routing. The earlier sections below describe how the candidate evolved. The release preserves #412's owner loop, leaves the legacy scheduler paused and gives Jev no new execution authority.

The [40 synthetic requests](evidence/system-one-repair-20261212/live.jsonl) returned from `jev-1.14.0` with 192 questions, 64,378 input tokens and 4,318 output tokens in 9.73 seconds of summed transport time. Actual billing is unknown. The first 33 ran before the last routing adjustment. The final seven used the same attempt ledger. No household records, real devices or live reasoning model were used. No further requests were needed.

| Evidence | Observed outcome |
|---|---|
| Original live results across both stages | 32 of 40 requests exactly matched all expected outcomes in their respective runs. The initial routing deferred three textbook-return obligations and dismissed two location changes. |
| Final policy on identical requests | 37 of 40 exact matches. All 40 project placements across 19 requests matched, including all five new held-out requests. The three remaining misses were safe memory abstentions. |
| Mixed memories, references and retries | No invented value was promoted. Two ambiguous references abstained. A French locker fact scored 0.78 for suitability in two identical requests. An unambiguous prior scored 0.78 for support, then 0.81 on an identical retry. The threshold remains 0.80. |
| Storage recovery | Reopening the store after each abstention found no partial claim or processed marker. The filter retry retained one proper dependency. Replaying the positive reversed-order locker vector by content committed the supported fact once. The identical live locker retry still abstained. |
| Late correction | The worker retained the previously dismissed item and published partial coverage. The operator saw pending analysis without raw content. A separate authorized scripted interpretation cleared that indicator and preserved an unresolved finding for the parent. Another user was denied access. |

The project decision table now requires stronger evidence for exclusion and permits review of an explicit project commitment when relevance exceeds even odds. The five improved placements informed this policy. The held-out sample is small and includes repeated bulletin text. The result does not establish general accuracy, first-pass recall in every order, automatic recovery from persistent uncertainty or autonomous delivery. See the [routing policy](../project-check-triage.md).

Sensei verified all release hashes, 175 focused tests, 30 Dojo scenarios, 40 exact archived requests under the final policy and four older replays. Scores were ownership 1/2, insight 1/2, resilience 2/2 and accountability 2/2. Autonomous resourcefulness, proactiveness and creativity were unexercised. Flo verified 108 offline tests and the 40 project placements. Necessity and feedback each scored 2/2, outcome and cost 1/2. The final regression selection passed 856 tests with six opt-in live-model skips and a simulated crash warning. The separate 30 Dojo fixtures passed. These selections overlap the earlier reviews.

To reproduce the release checks without network access, run the following commands from the repository root.

```sh
shasum -a 256 -c docs/agent-loop/evidence/system-one-repair-20261212/release.sha
PYTHONPATH=. .venv/bin/python docs/agent-loop/evidence/system-one-repair-20261212/dojo.py
PYTHONPATH=. .venv/bin/python docs/agent-loop/evidence/system-one-repair-20261212/dojo.py --prior
PYTHONPATH=tests:. .venv/bin/python -m pytest -q -s docs/agent-loop/evidence/system-one-repair-20261212/offline.py
```

## Integration check after [PR #412](https://github.com/khabaznak/alphonse-agent/pull/412)

The fast-forward pull confirmed that local and remote main were both at `f92799f564ddfa32e547d1be02b1de09930325ef`. None of the 70 incoming paths overlapped the existing System One work. All 25 candidate checksums matched. The owner loop retains the merged PR’s reasoning review, Study and verified receipt paths. This retest changed only a test fixture and this report.

| Offline checks on the combined checkout | Passed | Opt-in skips |
|---|---:|---:|
| Original 27 regression files on the updated branch | 784 | 6 |
| Remaining 14 test files from the PR plus context manifests, Study progress, owner action accounting and Codex provider tests | 382 | 5 |
| Jev HTTP doubles and attempt accounting | 27 | 0 |
| System One Dojo observations | 28 | 0 |
| **Distinct latest results** | **1,221** | **11** |

All 11 previously failing test IDs passed under the updated assertions. The memory check now inspects the conversation search schema. The withdrawal cases verify a truthful reply without exposing the skill instructions. The simulated crash still produced its expected thread warning. The 28 Dojo observations matched the saved records, and the four archived requests again matched all eight placements.

The additional suite initially had one failure. The same Gmail privacy test failed on a clean archive of the merge. Its synthetic omitted count of 22 also appeared in an allowed UTC timestamp. The [corrected fixture](../../tests/test_owner_gmail_search_conversation.py) uses seven digits and verifies that the count and both private guidance fields stay out of history and the follow-up prompt. All 27 tests in that file passed on rerun. The table uses the latest result per test and counts that file once. All 17 test files changed by the PR are included.

The repository collected 5,189 tests. Only the selections above were executed. Live model checks stayed off. The independent reviews below apply to the earlier snapshot.

## Original repair assessment

**The initial review held release pending live qualification.** The revised worker routed all eight previously observed school and advertisement placements as expected. A separate long-message exercise caught a coverage regression before review. The revised worker now reaches the seventh message within the same two calls. Live qualification followed in the release review above.

## What changed

- [Project triage](../../alphonse/agent_v2/project_triage.py) attaches one untrusted source to each question. [Question IDs are hidden from Jev](https://docs.typesafe.ai/primitives/noul). The shared state holds the project goal, query and null prior. The full review validates all four answers. High relevance and a clear commitment advance even when urgency or change is uncertain. A well-supported correction or immediate obligation can independently advance relevant evidence.
- [The worker](../../alphonse/agent_v2/services/project_triage.py) checks actual serialized question sizes before reserving analysis. Oversized inputs retain a reason and cost zero calls when rejected locally. A stale contract cannot suppress a source on resume or hide it from [pending analysis](../../alphonse/agent_v2/integration_management.py). Existing receipts remain intact. See the [full decision table and limits](../project-check-triage.md).
- [Memory review](../../alphonse/agent_v2/system_one.py) presents a single candidate to each support and suitability question, a single prior record to each support selector and a single pair to each comparison. Both candidate judgments must pass. Ambiguous, malformed or incomplete reviews leave the source retryable. Multi-request reviews validate the exact answer IDs per dispatch. [Knowledge processing](../../alphonse/agent_v2/core/memory/knowledge.py) carries cancellation checks through dispatches and retry backoff. Existing provenance, dependency and private write checks remain in force.
- Fourteen retired decisions moved to [the evaluation provider](../../alphonse/agent_v2/evaluation/legacy_system_one.py), including generic evaluation. Internal diagnostic callers and tests now opt into that provider. External users importing retired names directly may need to migrate. There is no measured latency saving. Planner, Study, receipt translation screening, message suggestions and progress permissions retain their existing roles. Translation templates and separate accounting for the receipt review call remain future work.

## What the worker did

A fictional household wants school obligations identified while unrelated advertising stays quiet. The adapter, accounts and clocks are disposable. The source worker, budgets, persistence, publication and access checks are production code.

| Exercise | Observed result | Evidence boundary |
|---|---|---|
| English and Spanish notices mixed with ads, both orders | Original 1/8, repaired 8/8 | Four exact archived source-specific requests to `jev-1.14.0` replayed through the new code. Four texts total. |
| Same four pairs through the acquisition worker | All four checks complete, one call each, expected evidence IDs | Archived vectors mapped by text to worker metadata. |
| Shorter screen on the same pairs | 8/8 | Reused only the relevance and commitment values of four-question answers. No live two-question result. |
| Seven 3,450-character records, deadline first or last | All seven reached, deadline routed to interpretation in both positions | Scripted answers matched exact source text. A supplied interpretation yielded a December 18 finding visible to the parent. A different user was denied. |
| Same size, correction first or last | First advanced. Last stayed pending and published partial coverage. | The last call lacked a change judgment. No automatic resolution or notification established. |
| Same size, urgent unrelated ad first or last | Both runs stayed quiet | Scripted low relevance and low project commitment. |
| Twelve long records | Two calls reached nine. Three remained pending with zero questions. | Call budget unchanged. |
| Four true and invented fact pairs in English, Spanish and French | Twelve owner-only readbacks matched in both orders and with the invention alone | Scripted extractor and judgments. This checks persistence and isolation. |
| Two plausible prior filters in either order | Both selections abstained | Scripted 0.5 probabilities. The later live checks also abstained. |

**Why the last call changes.** The original shared-state format fit seven long records in one request but failed to identify the target reliably. Repeating each source four times initially covered only three per call. With two authorized calls, the seventh deadline was retained but unseen. The first rehearsal recovered it only through a separately supplied interpretation. Under `project-check/3`, the last authorized call uses just relevance and commitment when that buys another intact record. In the seven-record control the worker asked 12 questions for the first three and eight for the last four. Both high advances, both low excludes, and all other combinations remain pending. Five records still get full review in two calls. The earlier [live journal](evidence/system-one-20261212/live.jsonl) shows 7,856 input tokens for four source-specific requests versus 4,536 for the original shared-state requests. Billing and live savings for the shorter screen are unknown.

The tests fix traversal order after the real access check so the first and last cases are reproducible. They establish routing and scoped readback. They do not establish autonomous interpretation, household delivery or a user-facing notification.

## Independent review

**Sensei passed the final replay, budget, scripted storage and legacy isolation scenarios. At this stage, live qualification was still on HOLD.** Sensei verified all 25 candidate hashes, 156 focused tests, four archived replays and the first 22 Dojo fixtures. The six additional offline controls cover the shorter counterfactual and ambiguous prior filters. Ownership scored 1/2 because a late correction stays open. Insight scored 2/2 on replay, resilience 2/2 and accountability 2/2. Autonomous resourcefulness, proactiveness and creativity were unexercised.

**Flo passed the last-call change** after rerunning 18 checks including all six long-message cases. Necessity and feedback scored 2/2 each, outcome and cost 1/2. Model discretion was unexercised. **Tester passed ten independent offline integration probes and 336 regressions** before the final coverage adjustment. Those probes caught the cross-request answer overwrite and cancellation between requests, both fixed and regression-tested. The final adjustment was independently checked by Flo and Sensei.

The wider final selection returned **737 passed, 11 failed and one simulated-crash thread warning** in 117.53 seconds. The same 11 failures were present in the original evaluation. One asserts specific memory prompt wording. Ten expect no ready draft on reversed or conditional named-skill instructions. No new failure appeared in this selection. It is a subset of the repository suite.

## Evidence and remaining work

[Candidate checksums](evidence/system-one-repair-20261212/candidate.sha) · [Replay runner](evidence/system-one-repair-20261212/dojo.py) · [Worker and memory fixtures](evidence/system-one-repair-20261212/offline.py) · [Latest observations](evidence/system-one-repair-20261212/offline.jsonl)

The isolated regression snapshot used `ad8b5ae8c595b0fe71ce51f556239a8ce94de695` plus the 25 listed files. It excludes concurrent prompt and owner-loop edits in the shared checkout. These historical checks used the original candidate with a short temporary path for Unix sockets.

```sh
shasum -a 256 -c docs/agent-loop/evidence/system-one-repair-20261212/candidate.sha
PYTHONPATH=. .venv/bin/python docs/agent-loop/evidence/system-one-repair-20261212/dojo.py --prior
PYTHONPATH=tests:. .venv/bin/python -m pytest -q -s docs/agent-loop/evidence/system-one-repair-20261212/offline.py
.venv/bin/python -m pytest -q tests/test_{agent_v2_system_one,jev_context_boundaries,owner_read_processor,owner_message_suggestion,owner_progress_review,owner_continuation_worker,owner_mcp_conversation,project_triage,memory_knowledge,memory_recall,owner_named_skill,agent_v3_clarification_resolution,agent_v3_projections,clarification_effect_review,coding_skill_service,freeform_effect_claim,owner_conversational_reminder,scheduled_handoff,skill_activation,skill_maintenance,skill_script_execution,system_one_memory_binding,project_check*,source_acquisition,findings,integration_management_status}.py --tb=short --basetemp="$(mktemp -d /private/tmp/jev.XXXXXX)/fixtures"
```

The initial repair relied on archived answers and scripted transports after the first evaluation used its 20 attempts. The release review above records the subsequently authorized live checks.
