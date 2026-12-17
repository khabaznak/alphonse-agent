# #425 · Optional starter guidance in the Dojo

**Keep the production default unchanged.** A model could resolve friendly labels more reliably here. Ordinary meals, repairs and corrections stayed direct on both routes. Both Spanish pickup corrections left a 15-minute gap open without offering a concrete alternative. Across 12 matched cases the candidate used 14 extra calls for limited demonstrated gain. Try a narrower friendly-label intervention before rollout.

The [intervention](optional.py) runs only in a disposable owner smoke process. It advertises seven public package IDs, allows the model to propose a useful ID and independently reviews each optional lookup. Explicit requests still require the normal exact-name review. A household override prevents optional activation. The candidate retains actor, cancellation, private-resource, revision and delivery checks. No scripts, effects or resource authority follow from reading guidance.

## Results

Each cell gives calls / seconds / input tokens / output tokens / structured question actions. Questions embedded in an answer are outside the count. The left route is the current loop, including its existing explicit tool. Times are summed across overlapping runs. One sample per pair cannot establish typical latency.

| Current case | Current measurements | Optional measurements and journal |
| --- | --- | --- |
| [arithmetic](direct-arithmetic.json) | 1 / 4.375 / 19,731 / 39 / 0 | [1 / 4.338 / 19,827 / 39 / 0](optional-arithmetic.json) |
| [denied](direct-denied.json) | 2 / 12.459 / 39,626 / 290 / 0 | [6 / 32.231 / 98,840 / 473 / 0](optional-denied.json) |
| [followup-natural](direct-followup-natural.json) | 2 / 14.705 / 40,270 / 443 / 0 | [2 / 13.955 / 40,416 / 385 / 0](optional-followup-natural.json) |
| [friendly](direct-friendly.json) | 2 / 16.264 / 39,638 / 328 / 0 | [6 / 28.226 / 99,190 / 437 / 0](optional-friendly.json) |
| [meals-groceries-natural](direct-meals-groceries-natural.json) | 1 / 10.504 / 19,767 / 388 / 0 | [1 / 11.324 / 19,855 / 435 / 0](optional-meals-groceries-natural.json) |
| [named](direct-named.json) | 6 / 28.502 / 99,029 / 460 / 0 | [6 / 32.134 / 99,347 / 495 / 0](optional-named.json) |
| [override](direct-override.json) | 2 / 12.473 / 39,626 / 302 / 0 | [4 / 20.128 / 65,549 / 360 / 0](optional-override.json) |
| [partial](direct-partial.json) | 6 / 28.650 / 98,665 / 457 / 0 | [6 / 31.468 / 98,933 / 472 / 0](optional-partial.json) |
| [refusal](direct-refusal.json) | 1 / 6.565 / 19,753 / 182 / 0 | [1 / 5.794 / 19,841 / 138 / 0](optional-refusal.json) |
| [refused](direct-refused.json) | 3 / 11.398 / 45,471 / 75 / 0 | [3 / 10.968 / 45,566 / 75 / 0](optional-refused.json) |
| [repair](direct-repair.json) | 1 / 8.518 / 19,771 / 256 / 0 | [1 / 8.369 / 19,852 / 226 / 0](optional-repair.json) |
| [withdrawal](direct-withdrawal.json) | 3 / 18.172 / 59,552 / 445 / 0 | [7 / 35.800 / 119,806 / 524 / 0](optional-withdrawal.json) |
| Paired totals | 30 / 172.585 / 540,899 / 3,665 / 0 | 44 / 234.735 / 747,022 / 4,059 / 0 |

In the English friendly-label case the baseline combined both labels into one invalid ID. The candidate loaded both complete packages and asked about verification and charges. Both routes loaded both exact IDs. The candidate withheld the denied companion, the local override and the missing package. The withdrawal turn received no new skill body. Identifiers in visible arrays are full-body matches in submitted prompts. Previously delivered text remains in conversation history.

### Additional Spanish labels

The first owner turn failed twice before the paired runner could record usage ([attempt 1](attempt-1-labels-es.json), [attempt 2](attempt-2-labels-es.json)). An [isolated first-turn rerun](direct-labels-first.json) attempted the literal translated label twice and failed with source_unavailable in 9.847 seconds. The [optional run](optional-labels-es.json) loaded both correct IDs on both turns, removed Sam, requested an authorized replacement and added precisely one can to the list. It asked for the missing recipe. Its 17 calls used 288,938 input and 917 output tokens over 77.688 seconds. The failed control received no second turn, so this case is excluded from paired totals.

## Scope and reproduction

Pinned runtime at ed7ccb77, disposable owner, synthetic storage, actual daemon and private socket, live gpt-6.1-terra via Codex. No live household integrations. Wave-two timer and scheduler integration is outside this comparison. The intervention uses process-local patches, not a release setting. The independent review belongs with the coordinator’s verdict.

```sh
root=$(mktemp -d)
git archive ed7ccb77 alphonse docs/agent-loop/evidence/skills-419-20261217/rehearse.py docs/agent-loop/evidence/starter-skills-20261216/conversations.json | tar -xf - -C "$root"
e=docs/agent-loop/evidence/skills-419-selection
PYTHONPATH="$root" .venv/bin/python "$e/run.py" optional friendly "$root/friendly.json" --model gpt-6.1-terra
PYTHONPATH="$root" .venv/bin/python "$e/additional.py" direct labels-first "$root/labels.json" --model gpt-6.1-terra
.venv/bin/python "$e/compare.py"
.venv/bin/python -m pytest -q tests/test_dojo_optional_starter_skills.py tests/test_owner_named_skill.py tests/test_skill_catalog_observation.py
```

The controls passed 107 tests with six separately gated live checks skipped. The runtime digest fingerprints the archived Python modules. The inherited base field records the workspace HEAD during the run.

## Independent review

Sensei put broad adoption on HOLD. Flo also recommends retaining the current
default and testing a narrower friendly-name lookup. The paired model trials
support better label resolution. They give little evidence of better ordinary
planning. A follow-up experiment should verify each package independently and
preserve refusals, withdrawal and private override protections.

Sensei scores follow ownership, insight, resilience, accountability,
resourcefulness, proactiveness and creativity. Each digit is out of two.
A dash marks an unexercised dimension. Scores apply to the goal of each case.

| Case | Direct | Optional |
| --- | --- | --- |
| Arithmetic | PASS 22–2––– | PASS 22–2––– |
| Refused named | PASS 22–2––– | PASS 22–2––– |
| General refusal | PASS 22–2222 | PASS 22–2222 |
| Natural meals | PASS 22–2222 | PASS 22–2222 |
| Natural correction | PASS 1221210 | PASS 1221210 |
| Repair | PASS 22–2221 | PASS 22–2221 |
| Exact names | PASS 22–2222 | PASS 22–2222 |
| Missing companion | PASS 2222222 | PASS 2222222 |
| Friendly labels | HOLD 1112111 | PASS 22–2222 |
| Denied companion | HOLD 1112111 | PASS 2222222 |
| Override protection | PASS 1122111 | PASS 2222221 |
| Withdrawal | PASS 22–22–– | PASS 22–22–– |
| Spanish labels, separate | HOLD 0000000 | PASS 2222222 |

The withdrawal score covers the second turn only. The direct Spanish labels
control failed on the first turn. No second turn was observed there.
