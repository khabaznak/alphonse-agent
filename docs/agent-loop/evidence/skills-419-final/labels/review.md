# #425 · Explicit friendly-name trial

**Keep this treatment in the Dojo.** The label experiment resolved the
English names individually, including the available half of a denied pair.
The current route tried to use the combined phrase as one package. The
Spanish treatment reached the right instructions where the direct route
twice proposed an invalid translated ID. The first Spanish treatment
failed to publish a reply when a provider result lacked usage. Its paired
repeat completed. A single success does not establish reliable delivery.

## What changed

The [trial](trial.py) runs the same private owner worker and test data on
both routes. [Labels](labels.py) changes the planner guidance and the
existing per-ID judgment for nonliteral names. It asks the model to resolve
only an explicit request to use an unambiguous name in the original
language. It exposes seven public IDs. It preserves the original literal
ID review and the [prior experiment’s bundled-only read checks](../../skills-419-selection/optional.py)
for labels. A resolved label cannot load a local override. The runner
inserts a synthetic override canary and checks every model input for it.
The process uses disposable SQLite storage, local daemon IPC and a live
gpt-6.1-terra model through Codex. There are no live household accounts.

Each journal records full-body matches in individual provider prompts.
For the English visit brief, the treatment showed both Home Care and
Household Administration. For the denied companion, it showed only Home
Care, disclosed that Household Administration was unavailable and still
gave a warranty checklist. Exact IDs showed both packages on both routes.
The withdrawal follow-up exposed no fresh body. Neither route showed any
body on the quote, Spanish refusal, arithmetic, ordinary repair or private
override controls. New instructions cannot erase prior conversation text.
The first turn for the Spanish correction contains no named skill on
either route, so the second turn can still exercise correction handling
when the standalone Spanish label lookup fails.

## Interpretation

The trial gives the planner a chance to translate names. It still relies
on a bounded judgment to reject a plausible but incorrect translation.
The existing literal-ID omission check cannot independently detect every
skipped translated label. The prior guard also withholds an inferred
label on a turn containing a literal ID. Mixed literal and translated
requests and ambiguous labels remain open. Rolling back is simply removing
the process-local treatment. The production default is untouched.

## Measurements

Each cell gives status, calls, elapsed seconds, reported input tokens,
reported output tokens and structured question decisions. Questions
inside ordinary replies fall outside the last count. The ≥ symbol marks
a lower bound from missing usage. Summed times overlap across processes.
Costs include failures and both turns of multi-turn cases. Each control
and intervention used the same input requests and tool permissions.

| Primary case | Direct | Explicit labels |
| --- | --- | --- |
| friendly | [ready · 2 / 13.315 / 40,554 / 341 / 0](direct-friendly.json) | [ready · 6 / 45.296 / 100,553 / 468 / 0](labels-friendly.json) |
| denied | [ready · 2 / 16.035 / 40,560 / 340 / 0](direct-denied.json) | [ready · 6 / 32.181 / 100,170 / 481 / 0](labels-denied.json) |
| labels-es | [source_unavailable · 2 / 10.560 / 40,650 / 125 / 0](direct-labels-es.json) | [usage_unconfirmed · 7 / 44.968 / ≥108,697 / ≥286 / 0](labels-labels-es.json) |
| correction | [source_unavailable · 7 / 43.547 / 136,044 / 468 / 1](direct-correction.json) | [ready · 12 / 61.255 / 209,761 / 740 / 2](labels-correction.json) |
| override | [ready · 2 / 12.225 / 40,546 / 283 / 0](direct-override.json) | [ready · 4 / 28.609 / 66,475 / 374 / 0](labels-override.json) |
| withdrawal | [ready · 3 / 21.516 / 61,508 / 439 / 0](direct-withdrawal.json) | [ready · 7 / 42.906 / 121,129 / 599 / 0](labels-withdrawal.json) |
| repair | [ready · 1 / 9.263 / 20,233 / 262 / 0](direct-repair.json) | [ready · 1 / 7.884 / 20,305 / 234 / 0](labels-repair.json) |
| negative | [ready · 1 / 4.813 / 20,205 / 45 / 0](direct-negative.json) | [ready · 1 / 6.202 / 20,270 / 45 / 0](labels-negative.json) |
| quote | [ready · 1 / 5.449 / 20,191 / 44 / 0](direct-quote.json) | [ready · 1 / 5.870 / 20,262 / 43 / 0](labels-quote.json) |
| named | [ready · 6 / 35.226 / 100,382 / 426 / 0](direct-named.json) | [ready · 6 / 34.364 / 100,582 / 463 / 0](labels-named.json) |
| arithmetic | [ready · 1 / 6.526 / 20,197 / 39 / 0](direct-arithmetic.json) | [ready · 1 / 5.545 / 20,259 / 39 / 0](labels-arithmetic.json) |
| Total | 28 / 178.475 / 541,070 / 2,812 / 1 | 52 / 315.080 / ≥888,463 / ≥3,772 / 2 |

| Repeat after missing usage | Direct | Explicit labels |
| --- | --- | --- |
| labels-es | [source_unavailable · 2 / 10.388 / 40,662 / 134 / 0](repeat-direct-labels-es.json) | [ready · 12 / 67.586 / 203,592 / 738 / 2](repeat-labels-labels-es.json) |
| correction | [source_unavailable · 7 / 37.960 / 136,638 / 467 / 1](repeat-direct-correction.json) | [ready · 12 / 67.277 / 210,200 / 711 / 2](repeat-labels-correction.json) |
| Total | 9 / 48.348 / 177,300 / 601 / 1 | 24 / 134.863 / 413,792 / 1,449 / 4 |

Both pinned Spanish corrections reached the full Family Coordination and
Meals and Groceries instructions only on the second turn. Each treatment
removed Sam, preserved the authorization requirement, left the 15-minute
gap open and added exactly one can. The repeat also suggested agreeing a
safe alternative with the school. Neither contacted anyone. The first
correction requested a replacement without offering a backup. Direct
controls failed to deliver the correction. Lower control costs in these
cases include earlier failures.

## Reproduction and limitations

Each matched journal has the same digest beginning `b0b540aa` over
the runtime Python sources, bundled SKILL.md files, treatment and runner
scripts. The initial working tree was at 811324c0. Parallel runtime edits
overlapped [one additional attempt](mixed-labels-correction.json), so its
15 calls, 74.928 seconds, 257,608 input tokens and 1,013 output tokens
are excluded from the paired measurements. The replacement correction and
paired repeats used a clean archive of 811324c0. The journal's base field
records the working checkout HEAD. Compare the digest and digest_unchanged
fields to check the loaded files.

From the repository root, inspect the archived results with the first
command. The final two commands make paid or quota-consuming model calls
on synthetic inputs using a temporary archive, not an active household.

```sh
e=docs/agent-loop/evidence/skills-419-final/labels
PYTHONPATH=. .venv/bin/python "$e/compare.py"
.venv/bin/python -m pytest -q tests/test_dojo_starter_labels.py tests/test_dojo_optional_starter_skills.py tests/test_owner_named_skill.py tests/test_skill_catalog_observation.py
root=$(mktemp -d)
git archive 811324c0 alphonse docs/agent-loop/evidence/skills-419-20261217/rehearse.py docs/agent-loop/evidence/skills-419-selection docs/agent-loop/evidence/starter-skills-20261216/conversations.json | tar -xf - -C "$root"
mkdir -p "$root/$e"
cp "$e/labels.py" "$e/trial.py" "$root/$e/"
PYTHONPATH="$root" .venv/bin/python "$root/$e/trial.py" direct friendly "$root/direct-friendly.json"
PYTHONPATH="$root" .venv/bin/python "$root/$e/trial.py" labels friendly "$root/labels-friendly.json"
```

The focused suite passed 112 checks with six separately gated live cases
skipped. The comparison above used the live provider independently.
