# Phase 20 · Do fewer CLI tools make reminder reviews faster?

**No measured latency benefit.** On December 28, 2026, the trial reduced input tokens for six reviews by 9.24% but took 3.11 more cumulative seconds to complete them. We kept the [experiment and five tests](review-tools.patch) in the Dojo only. Integrated Phase 20 runs use the original provider.

## Matched trials

A fictional owner asked for a guest-list reminder, then cancelled it. A separate owner declined a timer in Spanish. The real daemon, private Telegram listener, queue, SQLite scheduler, Codex subscription and model `gpt-6.3-astra` operated in disposable environments. Only the Telegram transport was simulated. The schedule clock jumped across the idle wait to ten or twelve seconds before the first alert. Each second spent in inference used one second of remaining lead. The check continued for two seconds past due. The second household advanced 21 virtual minutes after its reply. System time, conversation timestamps and provider calls ran on the host clock. These trials measure the effect of a deadline crossing during processing. They do not establish a reliable minimum lead time, physical delivery or the experience of a human speaker.

The [runner](rehearse.py) used a new process per row in this order. All values are wall seconds from the applicable owner message to the corresponding simulated send, except for the earlier commit observation. That observation was taken immediately after the transaction returned.

| Run | Save reply | Cancel reply | Cancel commit | Spanish opt-out reply |
| --- | ---: | ---: | ---: | ---: |
| [Baseline 10](base10.jsonl) | 12.495 | 11.832 | Missed | 11.932 |
| [Trial 10](trial10.jsonl) | 12.972 | 13.051 | Missed | 9.616 |
| [Trial 12](trial12.jsonl) | 12.880 | 10.551 | 10.530 | 10.237 |
| [Baseline 12](base12.jsonl) | 11.166 | 9.458 | 9.439 | 11.517 |

Both variants missed one of two deadlines. Both reported provider acceptance after their miss. Each missed reminder fired once. Both successful cancellations suppressed their alerts. Each Spanish reply confirmed that no reminder was created and no schedule appeared. Responses to opt-outs were faster in both trial rows. Neither cancellation nor creation was faster. With one comparison per lead time and variable planner latency, even the opt-out result is descriptive.

## Where the time went

Each row comprised three planner calls, two schedule reviews and one opt-out review. Every call returned usage. No CLI reconnect or inference failure occurred. All six review calls per arm had zero reported cached input tokens. Total router time includes authentication, CLI launch and completion. The first observed turn event occurs during the same process interval. Do not add it to total router time.

| Variant | Calls | Input | Output | Median router | Cumulative router | Median auth | Median spawn | Median time by turn start event |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline plans | 6 | 102,654 | 481 | 6.469 | 38.607 | 0.081 | 0.002 | 1.016 |
| Trial plans | 6 | 103,293 | 479 | 6.436 | 36.740 | 0.084 | 0.002 | 0.913 |
| Baseline reviews | 6 | 77,192 | 192 | 4.588 | 28.005 | 0.088 | 0.002 | 1.019 |
| Trial reviews | 6 | 70,063 | 216 | 5.269 | 31.115 | 0.083 | 0.002 | 0.919 |

The trial disabled CLI plugin, computer use, image generation and code mode catalogs for text-only owner evidence reviews. The installed Codex CLI 0.177.3 reported those four features as stable. It kept the provider, model, reasoning defaults, Alphonse tools, schemas, sandbox, authentication and reservation logic unchanged. The 24 calls used 353,202 input and 1,368 output tokens in 134.467 cumulative router seconds. Reducing an approximately one-second startup interval alone cannot recover the full time required for two serial decisions.

[Seven earlier direct probes](pilots.jsonl) used one synthetic bilingual false-save classification, 80,679 input tokens, 112 output tokens and 33.904 measured seconds. All yielded the expected judgment. Those exploratory rows used baseline settings twice, omitted plugins, agent tools and shell snapshot twice (`trial` in the pilot only), disabled the four trial catalogs with host skill discovery skipped twice (`minimal`), and used the four stable flags alone once (`stable`). They are excluded from the matched comparison.

## Reproduction

Use two disposable Phase 19 source copies, Python digest `66b76039b388547c1cc9225b4b3ff4eb8aa81c5031c78fe99293f5c28129f5c5`. In the second copy only, apply the patch using `git apply /absolute/path/to/review-tools.patch`. Its Python digest should be `65b2b7c579c689af926e64d7d6b8a8109fcf2d57c1c01e1b087598f3b7a978d5`. The five focused cases plus existing provider, subscription, media and timing tests passed 126/126. A simulated unsupported CLI flag correctly yielded no judgment or retry.

Set E to this directory, PY to the absolute virtual environment interpreter, BASE and TRIAL to the two copies. The first command only verifies saved journals. The remaining commands require authorized access to Codex and a new output directory. Reassess wording manually if the model returns different text.

```sh
"$PY" "$E/audit.py"
out=$(mktemp -d)
export PYTHONPATH=.
(cd "$BASE" && "$PY" "$E/rehearse.py" "$out/base10.jsonl" 10)
(cd "$TRIAL" && "$PY" "$E/rehearse.py" "$out/trial10.jsonl" 10)
(cd "$TRIAL" && "$PY" "$E/rehearse.py" "$out/trial12.jsonl" 12)
(cd "$BASE" && "$PY" "$E/rehearse.py" "$out/base12.jsonl" 12)
"$PY" "$E/audit.py" "$out"
```
