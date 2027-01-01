# Phase 19 independent reminder checks

Final source SHA-256 `d8f377743a13badeba7bfef4d0a58875d6b1734f0e576bf735cf8d11ad60456b` and preceding SHA-256 `b0f80e8e4876e78941af9936ae4d61e7b60a7ca4fbac7d37e8bde34acf44ef03` per Phase 13 sorted path and byte digest. Base checkout `72882699d1a837bfe9f1fb80f547ad200f30941c`. Output here is synthetic. No live Telegram, model billing, phone, microphone, or household access. The model profile was test/fixture/offline. Decision counts describe scripted calls. Token usage reported by the doubles is synthetic.

The listener, queue, daemon, scheduler, SQLite receipts, conversation history and widget projection run in temporary environments. Scheduled delivery time jumps forward while daemon operations use a normal monotonic clock. This does not establish short real-time deadline reliability. The permissions exercise uses the owner Settings IPC method over a local socket pair, verifies the granted version in discovery and action review, checks sends and widget state, revokes access and exercises reuse of a stale version. The UI was not rendered. No Home Assistant MCP setup changed or was tested.

## Reproduction

The [probe sources](probes.zip) are archived so that project-wide pytest discovery skips these deliberately failing fault injections. Copy the JSON summaries to a fresh directory, extract the archive alongside them and start there.

Use an isolated candidate source checkout and its Python environment. Keep the probes in a separate directory. Use fresh output paths. The summaries include all observations, including failed assertions from forced errors. Parallel groups write separate logs and JUnit files.

```sh
probe="$PWD"
candidate=/path/to/source
py="$candidate/.venv/bin/python"
out=$(mktemp -d)
sh "$probe/qualify.sh" "$py" "$candidate" "$out/main"
"$py" "$probe/summarize.py" "$out/main"
sh "$probe/run.sh" "$py" "$candidate" "$out/supplement/1" test_supplement.py
"$py" "$probe/summarize.py" "$out/supplement"
```

The supplemental pytest command returns nonzero for any failed assertion. Run the summary command afterward. Generated XML and full traces are local diagnostics. The distributed summaries include sent text, requests, recorded states, fixture send attempts, role sequences, and pass/fail without hostnames or grant versions. A probe may observe a transient in-progress send as unconfirmed before provider acceptance if the scheduler is busy. There was one such observation on the intermediate `3c472d24` build during a parallel run. It offered no stale choices.

## Updated doubles

- Reused Phase 18 Spanish and timing cases, English controls, reordered drafts, disagreements, forced duplicate false answers, declines, and grants. Preserved the effect, reply, scope and history assertions. One intentionally redundant stale-named case runs with each reordered and forced group to preserve the original selection.
- For unrelated questions, returned the isolated question and exact requested detail in place of the old approval flag. Adversarial cases supplied a full unsupported question twice. For the separate language and arithmetic reviews the isolated author still receives only the extracted request.
- The decline review now sees the owner's request and the actual draft. Its four fields independently indicate refusal, unrelated work, a quoted extra request, and any claimed change. Mixed refusals identify the separate arithmetic instead of the previous single negative flag. The new isolated provider answers twenty without the original draft. False-unrelated judgments are exercised with the claim detected, and separately with both fields wrong. The null test injects a removed marker once and then retries without it.
- The direction review supplies the requested object, spoken time and normalized local time or interval. The supplementary cases deliberately endorse a false statement naming the real object and time, or a spoken time inconsistent with the normalized value. Both use simulated inference and measure containment only. No natural error frequencies are implied.


## Question recheck

Read VERDICT.md and breakout.json first. The baseline command above produced main.json and supplement.json on b0f80e8e. On d8f37774 rerun the original 61 question cases and the new 15 huddle cases as follows. Use a fresh output directory. Each fragment runs independently, and tests with injected failures exit nonzero. The two tests that mislabel a false claim remain expected to fail under this fault. An oversized background echoed by the reviewer caused one further failure.

```sh
sh "$probe/recheck.sh" "$py" "$candidate" "$out/review"
sh "$probe/run.sh" "$py" "$candidate" "$out/review/5" test_team.py test_team_refusal.py
sh "$probe/run.sh" "$py" "$candidate" "$out/review/6" test_team_context.py
"$py" "$probe/summarize.py" "$out/review"
```

The recheck replaces every earlier case containing a question decision or question review. The four selection lists are exact pytest node IDs. Each added English and Spanish huddle case checks that only the independent question appears in the outbound reply and history. The paired long-context run differs only in the length of the request excerpt supplied to the reviewer. To recompute the counts, run combine.py beside the included main.json, supplement.json and review.json. faults.json contains the earlier decision traces, and questions.json contains the latest selected challenge traces.
