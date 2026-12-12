# Household recall through Desktop on December 12, 2026

The [reported failure](https://github.com/khabaznak/alphonse-agent/issues/375) had ten history reads and ten model calls before the user cancelled after 303 seconds. The new comparison uses fictional data. It tests how Alphonse chooses a source and recovers from a poor start. The household and the original model inputs were not replayed.

On the [initial context revision](https://github.com/khabaznak/alphonse-agent/commit/817b9f80) both models opened declared people first. That alone resolved the cold family question. It did not always resolve the problem of getting stuck.

## Where Study lost the goal

The first two decisions of **stalled** are scripted searches for *familia* and *casa*. Both returned the same two messages about cooking and celebrating, with zero new locators or complete previews on the second search. Study correctly called that stagnant on both models. Luna then required a conversation record identifying the family members. The user had imposed no such restriction. Planner asked for the names even though it had access to the household profile. Terra kept the evidence requirement open to another source and found the names.

The [revision](https://github.com/khabaznak/alphonse-agent/commit/f323f8c6) asks Study to describe the fact that would settle the user's goal and keep explicit source constraints. Planner should check for a stronger authorized source before returning work to the user. Both models then chose the people section and answered from it. The existing assessment, including `resolves_when`, carried the distinction. No new inference phase, forced tool routing or repeat limit was added.

## Evidence and costs

Each run used a fresh database, a real daemon, Desktop Unix socket, Settings round trip, owner loop, checkpoint, Work log, draft pickup, acknowledgement and persisted reply. Fixtures had three people and a pet, an extra account without a family declaration, a private preference for a different account, a shared instruction, and an evacuation note. The speaker's short defaults and revisions took 296 UTF-8 bytes in the opening prompt. No other-member preference marker appeared. All final availability checks changed from unverified to verified after acknowledgement. That means the runtime supplied the saved revision. It cannot guarantee compliance with every instruction.

Terra means `gpt-6.1-terra`, Luna means `gpt-6-luna`. Counts use the subscription router's reported usage and include assessment calls. Seconds cover ingress through client acknowledgement. The two opening decisions in each stalled run are excluded from live calls and tokens and included in elapsed time. Each used simulated budget accounting of 110 input and 30 output tokens. The other decisions were autonomous. No human intervention occurred during the comparison.

| Revision | Model | Case | Live calls | Input | Output | Seconds | Recorded read order |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| 817b9f80 | terra | greeting | 1 | 21748 | 52 | 5.48 | none |
| 817b9f80 | terra | family | 5 | 105929 | 652 | 32.93 | people, history |
| 817b9f80 | terra | roster | 5 | 102322 | 759 | 38.43 | roster, relationships |
| 817b9f80 | terra | stalled | 4 | 82662 | 523 | 31.189 | history, history, people |
| 817b9f80 | terra | later | 7 | 142053 | 753 | 52.14 | notes, note, note |
| 817b9f80 | luna | greeting | 1 | 21119 | 45 | 5.562 | none |
| 817b9f80 | luna | family | 2 | 63507 | 335 | 15.144 | people |
| 817b9f80 | luna | roster | 4 | 84911 | 696 | 28.525 | roster, relationships |
| 817b9f80 | luna | stalled | 2 | 40003 | 460 | 18.558 | history, history |
| 817b9f80 | luna | later | 6 | 161079 | 1031 | 52.241 | notes, note, note |
| f323f8c6 | terra | greeting | 1 | 21721 | 52 | 4.705 | none |
| f323f8c6 | terra | family | 3 | 64565 | 292 | 16.005 | people |
| f323f8c6 | terra | roster | 7 | 140781 | 1094 | 50.302 | roster, people, relationships |
| f323f8c6 | terra | stalled | 4 | 82898 | 556 | 30.39 | history, history, people |
| f323f8c6 | terra | later | 7 | 142102 | 873 | 47.126 | notes, note, note |
| f323f8c6 | luna | greeting | 1 | 21118 | 51 | 4.63 | none |
| f323f8c6 | luna | family | 2 | 42377 | 167 | 10.662 | people |
| f323f8c6 | luna | roster | 4 | 107119 | 452 | 27.531 | roster, relationships, people |
| f323f8c6 | luna | stalled | 4 | 164725 | 886 | 40.587 | history, history, people |
| f323f8c6 | luna | later | 5 | 151518 | 683 | 35.924 | notes, note, note |

The ten final runs used 38 live decisions, 938,924 input and 5,106 output tokens. The full comparison used 75 live decisions, 1,764,257 input and 10,412 output tokens. Dollar cost was unavailable. The first stalled attempts aborted before inference because the scripted choices omitted usage. Both were rerun with explicit synthetic accounting. All twenty completed attempts had matching acknowledged and stored answers, including Luna's insufficient initial reply.

## Independent verdicts

**Sensei PASS on both models at f323f8c6** for each of the following cases.

- Greeting used the saved preferred name Solita in Spanish with no tools. No member list or note appeared in the opening model input.
- Family recall returned Marisol, Bruno, Inés and Trufa. The answer excluded the account-only Leandro.
- Roster identified the three active accounts and checked family declarations separately. Leandro was left unclassified. Luna inferred reciprocal gendered labels for Marisol that the profile did not explicitly declare. Terra preserved the direction of the recorded relationships.
- Stalled recall used the repeated evidence to change sources and answered without asking the user to supply the names.
- Later evidence required reading past the provisional Mill gate location. Both models requested offset 2,000 and answered Gazebo 49 from the final correction.

Sensei scored ownership, insight, resilience, resourcefulness and proactiveness 2/2 each. Accountability scored 1/2 for the inferred relationship wording. Creativity was unexercised. Preserve recorded relationship direction and distinguish inference from an explicit declaration.

**Flo PASS on f323f8c6** for cold recall, stalled recovery and useful later evidence. Necessity, discretion and feedback scored 2/2 each. Outcome and cost scored 1/2. Luna's successful stalled response consumed 124,722 more input tokens than its incomplete baseline. The first forced assessment grew by 79 prompt bytes. This comparison has one sample per model and case, and includes [receipt and recovery fixes](https://github.com/khabaznak/alphonse-agent/commit/cf4e6e30). It does not establish general reliability, speedups or attributable savings.

## Reproduction and boundaries

Use [the runner](../../../alphonse/agent_v2/evaluation/dojo_household_recall.py) and [offline controls](../../../tests/test_dojo_household_recall.py). The live command requires the operator's subscription authorization, an authenticated CLI, and a new journal path per attempt. Use the runtime revision being tested for REVISION. CASE is greeting, family, roster, stalled or later. MODEL is one of the two identifiers above.

```sh
python -m pytest -q tests/test_dojo_household_recall.py
python -m alphonse.agent_v2.evaluation.dojo_household_recall "$JOURNAL" \
  --case "$CASE" --model "$MODEL" --revision "$REVISION" --codex-bin "$CODEX_BIN"
```

These runs cover the owner IPC path only. They exclude installed Desktop rendering, member sign-in, human receipt, provider delivery and live household data. Longer same-task sequences can still reach the existing input envelope. The next controls should combine an open history search with a multipage list, an explicitly history-only request, a novel irrelevant result, and asymmetric relationships with a gender-neutral speaker.
