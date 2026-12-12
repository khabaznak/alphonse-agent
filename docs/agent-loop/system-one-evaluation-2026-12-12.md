# Where System One earns its place

12 December 2026 · Alphonse `ad8b5ae8c595b0fe71ce51f556239a8ce94de695` · Evaluation only

For the subsequent implementation and its review, see the [repair evaluation](system-one-repair-2026-12-12.md). The source references and replay commands below describe the original revision.

**Keep Jev for bounded judgments. Repair project triage and memory review first.** The current owner loop already leaves planning, Study and proposal review to the reasoning model. Turning off System One globally would leave scheduled project checks incomplete, disable reviewed knowledge extraction where used, and lose localized device receipts and advisory message suggestions. No production behavior or settings changed.

## Decisions by path

| Path | Recommendation | Evidence |
|---|---|---|
| Owner planning, Study, tool choice, completion | Keep Jev out. Separate legacy code from the active provider when compatibility is checked. | No active owner calls found to the old admission, selection, Act or tactical judges. The [owner processor](https://github.com/khabaznak/alphonse-agent/blob/ad8b5ae8c595b0fe71ce51f556239a8ce94de695/alphonse/agent_v2/core/intelligence/simple_loop/owner_read_processor.py#L2324) uses [reasoning inference](https://github.com/khabaznak/alphonse-agent/blob/ad8b5ae8c595b0fe71ce51f556239a8ce94de695/alphonse/agent_v2/core/intelligence/simple_loop/owner_reasoning_review.py#L141) for proposal review. A Spanish temperature read through the owner worker returned 21.6 °C with one fixture read, two scripted decisions and zero Jev calls in both modes. |
| Scheduled [project checks](https://github.com/khabaznak/alphonse-agent/blob/ad8b5ae8c595b0fe71ce51f556239a8ce94de695/alphonse/agent_v2/project_triage.py#L45) | Bind each question to one record. Remove urgency and change as prerequisites for forwarding an explicit, relevant obligation. | Mixed batches matched 1 of 8 expected placements. A combined change matched 8 of 8 in exploratory replay. |
| [Knowledge extraction](https://github.com/khabaznak/alphonse-agent/blob/ad8b5ae8c595b0fe71ce51f556239a8ce94de695/alphonse/agent_v2/system_one.py#L583) | Retain validation. Separate claims and their supporting evidence, and test each claim independently. | A single order change flipped both judgments. Automatic acceptance saved an invented fact in a disposable store. |
| [MCP receipt translation](https://github.com/khabaznak/alphonse-agent/blob/ad8b5ae8c595b0fe71ce51f556239a8ce94de695/alphonse/agent_v2/core/intelligence/simple_loop/owner_mcp_reply.py#L53) | Keep the check while translations are generated. Compare reviewed localized templates for finite receipt types. | Six live checks matched their labels. The worker used the canonical receipt on rejection, outage or disabled review. |
| [Message suggestions](https://github.com/khabaznak/alphonse-agent/blob/ad8b5ae8c595b0fe71ce51f556239a8ce94de695/alphonse/agent_v2/owner_message_suggestion.py#L31) | Keep advisory. Preserve abstention and explicit control over disclosure of unsent drafts. | Replaying [November's recorded responses](jev-message-suggestion-assessment-2026-11-25.md) through unchanged questions produced 13 steer, 13 queue and 10 abstentions, all expected. No new live suggestion calls. |
| [Checkpoint progress](https://github.com/khabaznak/alphonse-agent/blob/ad8b5ae8c595b0fe71ce51f556239a8ce94de695/alphonse/agent_v2/core/intelligence/simple_loop/owner_read_processor.py#L2738) | Leave semantic assessment inactive in normal use. Keep deterministic pauses, cancellation, consent and continuation. | No production setter for the disclosure callback was found. Missing permission returned unknown with zero calls. The [previous rehearsal](dojo-progress-continuation-2026-11-23.md) injected both permission and a fake judge. |

The code search covered Python in `alphonse/agent_v2` outside evaluation. Thirteen public method names in [the provider](https://github.com/khabaznak/alphonse-agent/blob/ad8b5ae8c595b0fe71ce51f556239a8ce94de695/alphonse/agent_v2/system_one.py#L498) had no references outside that module in the search, including `classify_task_admission`, `curate_request_tools`, `evaluate_tactical_progress` and `judge_act`. This excludes the generic name `evaluate`. Dynamic and external callers remain possible. Removing dormant methods offers a maintenance benefit with no demonstrated owner latency saving.

## Scheduled school check

A fictional household wants school assignments and deadlines reviewed. In each language, one message contained an explicit obligation and one was an unrelated advertisement. Expected routing was `interpret` for the obligation and `irrelevant` for the ad, in either order. A pending item is unresolved. It was counted as a missed route, separately from a false exclusion.

The [request builder](https://github.com/khabaznak/alphonse-agent/blob/ad8b5ae8c595b0fe71ce51f556239a8ce94de695/alphonse/agent_v2/project_triage.py#L75) sends one shared list and four identical questions per record. Only the IDs differ. TypeSafe states that [question IDs are hidden](https://docs.typesafe.ai/primitives/noul) and [each question uses the shared state independently](https://docs.typesafe.ai/primitives). The [Score response format](https://docs.typesafe.ai/primitives/score) matched the parser. The problem was which source was being judged and what the application did with uncertainty.

| Input order | Current questions and policy | Source in each question, same policy | Same source-specific answers, simpler policy |
|---|---|---|---|
| English assignment, sofa ad | pending, pending | pending, irrelevant | interpret, irrelevant |
| Sofa ad, English assignment | interpret, interpret | irrelevant, pending | irrelevant, interpret |
| Spanish correction, planter ad | pending, pending | pending, irrelevant | interpret, irrelevant |
| Planter ad, Spanish correction | pending, pending | irrelevant, pending | irrelevant, interpret |
| Matches | 1/8 | 4/8 | 8/8 |

The first two columns used live Jev. The last column reused the second column's relevance and commitment probabilities offline. It forwarded both high (at least 0.80), excluded both low (at most 0.20), and held everything else. Applying that rule alone to the original answers matched 3/8. Two single-record English controls matched 2/2. These are four texts presented twice. The replay is a design lead, with no held-out estimate and no actual two-question cost measurement.

* **Ordering changed the result.** With the English assignment first, both records scored 0.77 relevance. With the ad first, both scored 0.85. The existing implementation sent both for interpretation in the latter order. No real obligation was falsely excluded in this sample. A false `irrelevant` result could hide work from [pending analysis](https://github.com/khabaznak/alphonse-agent/blob/ad8b5ae8c595b0fe71ce51f556239a8ce94de695/alphonse/agent_v2/integration_management.py#L158).
* **The decision policy independently blocked useful work.** With each source inside its question, the English assignment had 0.99 relevance and 0.97 commitment. Urgency confidence of 0.36 or 0.44 kept it pending. The Spanish correction was blocked by uncertainty about change. The request always supplies null prior evidence. Allow a relevant obligation through even if urgency or change is unsettled. Preserve a separate path for corrections and urgent information without explicit commitments.
* **The client and service disagree about capacity.** The [service](https://github.com/khabaznak/alphonse-agent/blob/ad8b5ae8c595b0fe71ce51f556239a8ce94de695/alphonse/agent_v2/services/project_triage.py#L39) considers up to 16 records of at most 4,096 bytes each. A 65,536-byte state limit coexists with a [28,000-byte per-question guard and 56,000-byte request guard](https://github.com/khabaznak/alphonse-agent/blob/ad8b5ae8c595b0fe71ce51f556239a8ce94de695/alphonse/agent_v2/jev_context.py#L7). Seven synthetic 3,450-character bodies reached the fake transport. Eight caused zero transports, one charged analysis slot, 32 reported questions, an `unavailable` receipt and eight pending items. The service treated those receipts as processed attempts and ended the run partial. Distinguish local size refusal from provider failure. Preflight the actual serialized questions, split only within the authorized budget and retain unfinished evidence for recovery.
* **Disabling the provider** left both records pending and the run partial. Replaying the English decision vectors through the acquisition worker reproduced partial versus complete outcomes. These runs used a fake source adapter and the worker's own normalized metadata. They tested downstream interpretation of the answers, independently of live model quality.

## Memory and verified effects

**Memory.** The synthetic source said the kitchen filter was FX-204. The two candidate facts both cited that exact quote, but one claimed FX-999. The [reviewer](https://github.com/khabaznak/alphonse-agent/blob/ad8b5ae8c595b0fe71ce51f556239a8ce94de695/alphonse/agent_v2/system_one.py#L583) references candidate numbers in prose, so the cause may differ from the hidden-ID bug. It also combines support, suitability, relation and persistence checks.

| Candidate order | Live support probabilities | Review | Disposable store after replay |
|---|---|---|---|
| 204, 999 | 0.94, 0.95 | accept both | both disputed |
| 999, 204 | 0.01, 0.01 | reject both | neither retained |
| 999 alone | 0.01 | reject | nothing retained |

Live probes used a compact synthetic source. For downstream replay, the [knowledge processor](https://github.com/khabaznak/alphonse-agent/blob/ad8b5ae8c595b0fe71ce51f556239a8ce94de695/alphonse/agent_v2/core/memory/knowledge.py#L637) received the same texts, scripted extraction and a scripted conflict judgment when both survived. Both mixed runs marked the source processed. A separate counterfactual forced acceptance of the unsupported singleton and it became active. This demonstrates the value of a semantic check. The [runtime](https://github.com/khabaznak/alphonse-agent/blob/ad8b5ae8c595b0fe71ce51f556239a8ce94de695/alphonse/agent_v2/runtime.py#L359) disables extraction when the provider is absent. The [registered candidate skips ledger hooks](https://github.com/khabaznak/alphonse-agent/blob/ad8b5ae8c595b0fe71ce51f556239a8ce94de695/alphonse/agent_v2/core/core.py#L892). This test does not establish corruption in household memory or exposure on ordinary owner turns.

**Receipts.** Live Jev accepted three faithful Spanish or French translations. It rejected a reversed device state, a claim of causing an observed state, and added advice to repeat an uncertain operation. The last case passed the state and outcome cutoffs but scored 0.07 for recovery guidance. Retain that independent question.

Four disposable worker runs each observed one simulated switch command and one readback. With exact payload replay, a faithful Spanish translation reached draft pickup. A causation claim fell back to the canonical English state report. An injected provider outage did the same. Disabling Jev skipped both translation and review. No command was repeated. The [translation reservation](https://github.com/khabaznak/alphonse-agent/blob/ad8b5ae8c595b0fe71ce51f556239a8ce94de695/alphonse/agent_v2/core/intelligence/simple_loop/owner_mcp_reply.py#L98) covers one reasoning call. The [separate Jev check](https://github.com/khabaznak/alphonse-agent/blob/ad8b5ae8c595b0fe71ce51f556239a8ce94de695/alphonse/agent_v2/system_one.py#L894) can take another three seconds and the deadline is checked again after it returns. Account for both calls and pass the remaining deadline to the second.

## Independent review and next decision

**Sensei gave HOLD overall** on the observed revision. School routing received HOLD with insight 0/2, resilience 1/2 and accountability 1/2. Memory received HOLD with insight 0/2 and accountability 1/2. The six translation judgments received PASS with insight and accountability each 2/2. That PASS covers only the judgments. Other traits were unexercised. The additional worker write replays above were verified separately. No autonomous Planner or Study behavior was scored.

**Flo** recommended leaving planning to the reasoning model and repairing project checks first. Scores were necessity 1/2, model discretion 2/2, feedback and control 1/2, and outcome and cost 1/2. Flo independently reproduced repeated question bodies and the size mismatch.

Before adopting changes, compare a relevance-only screen, the two-question rule and corrected four-question routing on new multilingual examples. Include unrelated but urgent material, corrections without obligations, neutral notices, ambiguous requests, attachments and long batches. Shuffle order and compare each record with its single-record control. For memory, vary candidate order, scope, dates, identifiers and support dependencies. Verify recalled records, downstream routing, access revocation, cancellation and cost. Require fresh Sensei review on any behavior change.

## Evidence and reproduction

[Live journal](evidence/system-one-20261212/live.jsonl) · [Offline outcomes](evidence/system-one-20261212/offline.jsonl) · [Probe and replay](evidence/system-one-20261212/probe.py) · [Dojo fixtures](evidence/system-one-20261212/offline.py)

The 20-attempt authorization is exhausted. The first sandbox connection failed. The shared attempt ledger counted it and 19 successful requests to TypeSafe. The requested model was `jev-latest`, returned as `jev-1.14.0`. Successful responses reported 20,001 input and 2,146 output tokens across 95 questions. Summed transport time including the failure was 5.22 seconds. The four current batches used 4,536 input tokens and four source-specific batches used 7,856. Actual billing and failed-call usage are unknown. No household data, real devices, account providers or live reasoning model were used. Draft pickup used a simulated local peer and a disposable daemon, without the Desktop UI.

Replay offline from the repository root with the following commands.

```sh
PYTHONPATH=. .venv/bin/python docs/agent-loop/evidence/system-one-20261212/probe.py
PYTHONPATH=tests:. .venv/bin/python -m pytest -q -s docs/agent-loop/evidence/system-one-20261212/offline.py
```

All 19 returned requests replayed with identical payloads and decisions. The 18 diagnostic checks passed, including reproduction of the defects. An initial fixture run failed five project cases due to an incorrect MIME field name, corrected before rerunning.

The wider offline suite ran the following selection with a fresh short temporary directory for Unix sockets.

```sh
.venv/bin/python -m pytest -q tests/test_{agent_v2_system_one,jev_context_boundaries,owner_read_processor,owner_message_suggestion,owner_progress_review,owner_continuation_worker,owner_mcp_conversation,project_triage,memory_knowledge,memory_recall,owner_named_skill}.py --tb=short --basetemp="$(mktemp -d /private/tmp/s1.XXXXXX)/fixtures"
```

Initial results were 338 passed and 49 failed with sandbox socket restrictions, then 365 passed and 22 failed with long socket paths. The short-path run outside the sandbox finished with **376 passed, 11 failed** and one thread warning in the simulated crash test. One failure expected a specific memory prompt string after a successful draft. Ten named-skill tests expected no ready draft after a reversal or conditional instruction. In one instrumented reversal rerun, the scripted model requested the skill, received no fixture instruction text and produced a generic reply without invoking Jev. A ready draft alone does not establish skill execution. These failures remain open and have no established causal link to Jev.
