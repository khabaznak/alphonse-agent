# Latency in live follow-ups

Milestone 19, [#469](https://github.com/khabaznak/alphonse-agent/issues/469) and [#478](https://github.com/khabaznak/alphonse-agent/issues/478).

## Observation

In the [phase two checking journal](evidence/hands-free-phase-two/checking.jsonl) the model chose the same three actions on each turn. It searched for a topic, read the original plan with five neighboring messages requested, then searched for more details. The verified source read already included a nearby progress update. Only the plan reached the model through that read. Even when the visible exchange supplied plausible referents, the guidance encouraged searching history on any ambiguous follow-up.

| Checking turn | Conversation tool calls | Total model calls | Input / output tokens | Seconds from ingress to acknowledgement |
| --- | ---: | ---: | ---: | ---: |
| Recover activity | 4 | 5 | 111,261 / 404 | 30.41 |
| Clarify the reference | 3 | 5 | 102,743 / 248 | 28.28 |
| Apply new information | 4 | 5 | 115,918 / 369 | 31.07 |

The clarification itself took two calls including a separate check on the question. The first three calls consumed 66,932 input tokens and 17.71 seconds before the model chose to ask which item the owner meant. This is a single observation.

## Timed retry

In the [phase three journal](evidence/hands-free-phase-three/checking.jsonl), the clarification used two calls including review, 34,276 input tokens and 70 output tokens. The question reached acknowledgement in 12.97 seconds, 15.31 seconds earlier than in phase two. Recovering the activity took 24.30 seconds and applying the answer took 21.00. The three turns together fell from 15 to eight calls. The [full comparison](dojo-hands-free-phase-three-results.md) includes the other cases and slower responses.

## Changes and safeguards

The planner now distinguishes recovering a missing activity from choosing between visible alternatives when only the owner can resolve the reference. It can ask the question right away. The independent question check still runs. Search remains available for gaps, omitted context, earlier decisions and later corrections. No conversational phrase list or new call limit is involved.

A completed original-message read with explicitly requested neighbors now shows nearby context from the same channel as the selected message. The existing native operation verifies access and captures that context. The processor uses those same receipts after revalidation. A zero or omitted neighbor count adds no text to the model view. The automatic recent window is unchanged. A nearby message can be unrelated and does not grant authority.

The projection skips turns already visible in recent history. It preserves role, sequence, observation time and source ID. A clipped neighbor gets a locator so the model can request the original instead of relying on partial text. Under context pressure optional neighboring text drops ahead of the source body, with an omission indicator. A narrower search can recover missing material. No separate lookup or new store is introduced. A sample projection of one adjacent update from the checking fixture added 299 UTF-8 bytes with a standard UUID, single-digit sequence and ISO time. Many long neighbors can cost more.

## Phase five follow-up locators

An ordinary Desktop turn can use `prior_reads` on a recent acknowledged reply to locate a previously read owner message. If a missing detail matters, Alphonse can read that original and its neighbors directly. The model decides whether the current exchange already answers the question, whether to read a source, or whether another search is useful.

The history renderer validates the reply and its sealed evidence before supplying any locator. It includes only original, private owner messages in the same project. A search hit alone cannot produce a locator. The hint contains a source ID and the previous neighbor request. A `later_activity` flag means the owner spoke again in the original channel between the two requests. This may be a correction or an unrelated discussion. The flag cannot establish what changed. Check for corrections beyond the returned neighbors when relevant.

Pointers use only remaining space in the existing recent window after messages and corrections. They can be absent, for example after redaction or when the window fills. Search and the existing earlier-message locator remain available. Reopening a source performs a fresh authorized read with the usual publication checks. No plan text or authority is copied from a prior tool result. The automatic hints are excluded from separate conversations, scheduled work and Telegram turns.

The [continuity controls](../../tests/test_owner_continuity.py) cover corrections, unrelated channels and owners, project boundaries, prior search results, deletion between turns and withdrawal after a fresh read before client acknowledgement.

## Recheck

The offline controls in [test_owner_live_followup.py](../../tests/test_owner_live_followup.py) use synthetic SQLite history, a real owner worker and scripted inference. They exercise the neighbor projection, unrelated channels and owners, clipping, withdrawal before acknowledgement, and immediate reviewed clarification in English and Spanish. They verify mechanics only.

```sh
.venv/bin/python -m pytest -q tests/test_owner_live_followup.py tests/test_owner_recent_conversation.py
.venv/bin/python -m alphonse.agent_v2.evaluation.dojo_hands_free "$OUT/checking.jsonl" --case checking --model "$MODEL" --revision "$REVISION"
```

Use independent fixture databases and a new output directory for each authorized model trial. Also compare dinner, exhibition, delayed and the topicless handoff. Measure from each ingress to the matching acknowledgement. Count every inference including reviews and inspect which earlier constraints reached each decision. A quicker answer that drops a necessary wait, asks an avoidable question or guesses the referent fails the behavior check. Real-model timing varies with service load, so compare both time and calls and retain regressions.
