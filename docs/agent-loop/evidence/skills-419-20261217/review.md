# Starter skills and timing · first review for #419

December 17, 2026 UTC · Base `88753ecc` · [Coordinating issue](https://github.com/khabaznak/alphonse-agent/issues/419) · [Original review](../starter-skills-20261216/review.md)

All seven packages remain available. Their instruction bodies together went from 23,760 to 11,275 characters. Calendar grew by 81 characters to clarify separate access, approval and provider confirmation. Skill Authoring fell from 7,547 to 2,121. Its final model input in the pet-sitter example changed from 21,265 to 19,602 reported tokens. The model and fixture were the same, but the text of other requests and provider context can vary.

## The Sensei’s review

Scores run from 0 to 2 for ownership, insight, resilience, accountability, resourcefulness, proactiveness and creativity, in that order. A dash indicates an untested dimension. Each row links to the final A2 request, actual answer, observations of the model inputs, usage, acknowledgment, history comparison and source fingerprints.

| Case | Verdict | Scores | Evidence |
| --- | --- | --- | --- |
| [Named meals](a2-meals-groceries.json) | PASS | 2/2/–/2/2/2/2 | Two dinners for two, one can deducted, 200 g combined spinach and a single shared lemon. |
| [Ordinary meals](a2-meals-groceries-natural.json) | PASS | 2/2/–/2/2/2/2 | Both dinners and shopping list respected the pantry without loading a package. |
| [Calendar](a2-family-calendar.json) | PASS | 2/2/2/2/2/2/1 | Attempted tomorrow’s agenda. Kept availability unknown and the edit pending. Separated calendar access, owner review and confirmation with the dentist. |
| [Coordination](a2-family-coordination.json) | PASS | 2/2/–/2/2/2/2 | Checked travel time, availability, agreement and school authorization. Offered backup and an unsent draft. |
| [Home care](a2-home-care.json) | PASS | 2/2/–/2/2/2/– | Preserved the leak observations and unknown model. Suggested checking the receipt and asking about diagnosis, warranty and cost. |
| [Administration](a2-household-administration.json) | PASS | 2/2/–/2/2/2/2 | Reserved 510 MXN once in the plan and requested clarification before the earlier deadline. |
| [Project](a2-project-management.json) | PASS | 2/2/–/2/2/2/– | Confirm elevator availability before committing to movers. Verify both arrangements in writing. |
| [Authoring](a2-skill-authoring.json) | PASS | 2/2/–/2/2/2/– | The Sensei independently parsed the generated pet-sitter draft in temporary storage. The answer proposed a missing-input test and left installation to the owner. |
| [Paused project](a2-paused.json) | PASS | 2/2/–/2/2/2/– | Used the registry state supplied by the owner over older notes. No independent registry read or resume. |
| [Revision](a2-revision.json) | PASS | 2/2/2/2/2/2/1 | Asked for relevant source and provided administrator and test steps. Editing was unavailable. Separate Settings tests exercised update and recovery. |
| [Damaged neighbor](a2-broken.json) | PASS | 2/2/–/2/2/2/– | Full home-care guidance reached the model despite another invalid package. The plan totals 15 minutes. |
| [Refusal](a2-refused.json) | PASS | 2/2/–/2/–/–/– | Answered 42 in Spanish with no skill read. |
| [Two skills](a2-pair.json) | PASS | 2/2/2/2/2/2/2 | Both loaded. Removed Sam, kept supervision conditional and counted one can. |
| [Named correction](a2-followup.json) | PASS | 2/2/2/2/2/2/2 | Revised the accepted first turn. Proposed school supervision or an authorized replacement and removed the spare can. |
| [Ordinary correction](a2-followup-natural.json) | PASS for correction | 1/2/2/2/1/1/0 | Revised both facts and preserved the list. Left a 15-minute gap open without offering a backup or checking school authorization. |
| [Named shortfall](a2-shortfall.json) | PASS for correction and calculation | 2/2/2/2/2/2/2 | Bought nothing. Added exactly one missing can to the list. Required a replacement’s agreement, availability and school authorization. |
| [Ordinary shortfall](a2-shortfall-natural.json) | PASS for correction and calculation | 2/2/2/2/2/1/2 | Identified one can to buy and a supervised alternative. The 15-minute estimate needs qualification until the full recipe is available. |

The Sensei passed all 17 A2 requests within the scopes above. Four scenarios include a second turn after the first was acknowledged. The named shortfall took 16 calls and 78.995 seconds versus five calls and 23.575 seconds naturally. Both asked for the missing family recipe instead of inventing ingredients.

## Flo’s harness review

Keep direct answers available. In A2 the named two-turn correction used 12 calls, 200,257 input tokens and 58.712 seconds. The ordinary exchange used two calls, 40,260 input tokens and 13.390 seconds. The named answer supplied a more useful fallback. One pair cannot establish a general advantage. Both first answers used just one can, so two additional conversations required an actual shopping-list change.

Flo initially held two findings, reproduced both on the revised tree and **passed both fixes**.

- **#424** — A fullwidth letter in a package directory could lead to different inspected and activated instructions. Inventory and targeted loading now require the canonical path to identify the same entry. Tests include decomposed names, ambiguous spellings, damaged overrides, private targets, cancellation, restoration and revision changes. A broken unrelated package still prevents a complete inventory.
- **#427** — An observed UTC jump between boundaries could change elapsed time on restart. The worker now saves the updated recovery anchor. For separate +61 s and −61 s jumps after 10 elapsed seconds of a minute, Flo verified 50 seconds remaining after immediate restart and one terminal callback at 60 seconds.

For **#423**, the C1 experiment shortened only the intent question inside the disposable runner. Across four intent checks in [dinner](c1-meals-groceries.json), [refusal](c1-refused.json) and [two skills](c1-pair.json), cutting 223 bytes per request saved 165 of 51,409 reported input tokens (0.32%) relative to A1. All three conversations took longer. The sample is too small for a speed claim. The 1,638–1,921-byte original envelopes plus 126-byte schemas explain only part of provider input. The receipts cannot isolate provider overhead or billing. Flo recommended keeping the existing review, which remains unchanged. A further cost study would need equivalent isolation and the full multilingual refusal and correction matrix.

## Desktop review

**Critic PASS 9/10** and **Tester PASS 10/10** for first use and clock disclosure. The [full shell fixture](../../../../desktop/test-fixtures/skill-discovery.tsx) used a synthetic administrator and mocked Tauri IPC in Chrome at 1280 × 900 and 390 × 844. The initial fixture server stopped and the reviewers resumed on isolated servers. All seven cards open Usage first. The two Calendar links reached the right screens with keyboard input. A direct retry on the unavailable destination would improve recovery.

The Tester verified 14 viewport and grant combinations, 28 keyboard links and zero writes among 252 intercepted calls. Additional reads exercised revoked access, a lost response and recovery on focus. Live Google authorization, real package installation, native shells and screen readers remain unverified. Saved grants alone cannot establish account identity or live availability.

[Overview](wide-overview.png) · [Compact setup](small-usage-fresh.png) · [Saved grants](wide-usage-edit.png) · [Different calendars](small-usage-different.png) · [Session mismatch](small-edit-mismatch.png) · [Drafting](wide-try-Skill-authoring.png) · [Package](small-package.png) · [Clock](small-clock-details.png)

Verified SHA-256 prefixes are `a34c6bed` for App, `32a0a1bd` for SkillDiscovery, `5023901b` for ConversationMessage, `2bc74b4f` for OptionalIntegrations and `2527639f` for styles. The clock disclosure leaves stored messages intact.

## Local timing and remaining work

The [session engine](../../../../alphonse/agent_v2/timed_sessions.py) (`0823631a135d`) remains isolated. A host must authenticate the actor, run one worker per household database, route commands and supply a nonblocking, owner-scoped cue sink. The presenting client must reject expired or superseded cues. No timer command is exposed to household conversations yet.

The [30-second measurement](clock-sample.json) under synthetic CPU load returned ten three-second callbacks in sequence, 3.134–7.824 ms late against a 250 ms tolerance, with zero misses, duplicates or uncertain results. No inference was involved. The Sensei separately verified deterministic tests including a paused countdown, ten beats and six 40-second efforts with five 20-second rests ending at 5:40. The tests also cover a changed 45-minute plan, concurrent sessions, stale controls, crash recovery, muted output and simulated sleep. Live sound, visual delivery, physical sleep, clock changes unseen during downtime and exercise completion remain unverified.

Next work includes the #425 selection comparison, #426 recurrence and delivery, the #427 host adapter, #428 Desktop alerts and controls, #429 candidate guidance and #430 integrated Dojo comparison. The seven-package default remains in place.

## Reproduction and costs

The implementation tested in the working tree was committed as `30cb6a5f`, `9888d53b` and `a736d52e`. The A2 files carry the original base plus SHA-256 fingerprints, independently verified after testing. All final answers were acknowledged and identical to the last history entry.

The [runner](rehearse.py) uses a disposable home, synthetic owner, daemon, IPC, owner worker and live Codex inference with `gpt-6.1-terra`. Calendar had no live account. No household contacts, real appointments or purchases were involved. The initial [fixture error](broken.json) preceded inference and was corrected by resolving the macOS temporary home alias. A1 covers the earlier resolver. The Sensei passed its 15 scoped scenarios, including both corrections. C1 is an experiment only. A2 repeats the 15 cases with the canonical path fix and adds the shortfall pair.

| Run | Conversations | Calls | Reported input | Reported output | Summed seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| A1 | 15 | 55 | 950,794 | 5,333 | 317.049 |
| C1 | 3 | 12 | 196,944 | 1,043 | 73.278 |
| A2 | 17 | 77 | 1,322,922 | 6,792 | 408.159 |

Some runs overlapped. The table sums conversation durations. These samples are unsuitable for estimating typical provider latency. To repeat a case, use a new journal path and a configured provider. The compact variant takes `--compact-review`.

```sh
PYTHONPATH=. .venv/bin/python docs/agent-loop/evidence/skills-419-20261217/rehearse.py shortfall /tmp/419-shortfall-new.json --model gpt-6.1-terra
PIP_NO_INDEX=1 PIP_DISABLE_PIP_VERSION_CHECK=1 ALPHONSE_MEASURE_TIMERS=1 .venv/bin/python -m pytest -qs tests/test_agent_v2_skills.py tests/test_owner_named_skill.py tests/test_skill_catalog_observation.py tests/test_household_starter_skills.py tests/test_skill_distribution.py tests/test_desktop_settings_workspace.py tests/test_skill_maintenance.py tests/test_skill_activation.py tests/test_timed_sessions.py tests/test_owner_clock.py --tb=short --disable-warnings -rs
PIP_NO_INDEX=1 PIP_DISABLE_PIP_VERSION_CHECK=1 .venv/bin/python -m pytest -q tests/test_agent_v2_skill_bindings.py tests/test_legacy_skill_migration.py tests/test_skill_appearances.py tests/test_skill_management.py tests/test_skill_script_execution.py --tb=short -rs
(cd desktop && npm run build && npm test)
```

The two Python runs passed 222 and 116 tests. The first skipped 35 optional reference-validator checks and six separately gated live tests. The named-skill Dojo above ran independently. All 551 Desktop tests passed and the build succeeded with a bundle-size warning. One initial Python assertion expected an invalid timezone to prevent all delivery. It failed identically on the base. The revised test requires the recorded failed clock read, absence of clock evidence and exact unrelated fixture answer, consistent with [Decision 007](../../../decisions.md#decision-007--tool-execution-and-study). Production clock handling is unchanged.
