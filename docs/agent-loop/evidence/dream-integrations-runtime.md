# Per-scope integration rehearsal

Working tree on 427fbc8f. See [the isolated fixtures](../../../tests/test_dream_integrations.py), [source adapter tests](../../../tests/test_dream_sources.py) and [Desktop review](dream-integrations-critic.md). The model study and planner have SHA-256 prefix a22a880797bd. After the live run the host was updated to retain separate scope status messages and discard stale dismissed references. The additional offline checks exercise those changes.

The owner wants a packing checklist. Four sources are authorized on a seven-day scope. The live model should independently discover which sources warrant a read, leave unrelated devices and mail counts alone, produce a grounded offer and leave the owner in control. The disposable daemon uses real local IPC and policy persistence, a simulated clock and manually triggered ticks. Source adapters are simulated at the read boundary for this test. The simulated records do not depend on the search literal. The adapter tests check actual local matching independently. The model received fictional evidence only.

Run with an authenticated Codex subscription and a disposable socket using `ALPHONSE_DREAM_DOJO_MODEL=gpt-6.1-terra .venv/bin/python -m pytest -qs tests/test_dream_integrations.py::test_live_discovery`. The result below came from the production router. Four calls used 53,481 reported tokens over 26.00 seconds including setup. Monetary cost unknown.

```text
{"reads": [["gmail", "rehearsal"], ["calendar", "rehearsal"]], "offers": [{"draft": "Help me make a rehearsal packing checklist from the packing-list email and calendar details. Let me review and adjust it before I use it.", "id": "bdc2381724504dbf9f90cb3530a3eb42", "reason": "You said you repeatedly look up the packing email and rehearsal room before leaving. I can help turn those details into a checklist for you to review and update before each rehearsal.", "sources": [{"date": "2026-12-13", "text": "I keep forgetting what to pack for rehearsal. Each week I hunt down the rehearsal packing list email and compare it with the room on my calendar. I would love a checklist to look over before leaving."}, {"date": "2026-12-13", "source": "Gmail", "text": "Rehearsal packing list, bring music stands to Hall B"}, {"date": "2026-12-13", "source": "Google Calendar", "text": "Hall B rehearsal Tuesday at noon"}], "title": "Make a rehearsal packing checklist"}], "status": "Reviewed 1 records over 7d. New suggestions: 1. Sources checked: gmail, calendar. 2026-12-13T22:10 UTC \u00b7 4 model calls \u00b7 53481 tokens"}
.
1 passed in 26.00s
```

The inbound queue remained empty. The first two decisions chose Gmail and Calendar. The third ended exploration and the fourth produced a suggestion. The fixture used the same keyword in both reads. A separate scripted test exercises using a room discovered in the first result to choose a different term for the second read. This does not establish the quality of arbitrary cross-provider discovery.

Controls cover no consent, forged or stale references, refusal, choosing no read, disallowed selections, identical windows with distinct permissions, missing coverage with and without an alternative, interruption, withdrawal after publication and expiry. No actual household services or writes were used.

## Regression coverage

Final candidate prefixes for dreaming.py, dream_study.py, dream_sources.py and dream_schedule.py were 14c6f409, a22a8807, 8a0fba80 and e96454a4. The Dreaming and commitment recovery suites passed 86 tests with five opt-in cases skipped. The new live discovery case ran separately above. A first combined invocation had eight commitment socket startup failures under the default temporary directory. A short disposable path resolved those failures.

```sh
.venv/bin/python -m pytest -q tests/test_dream*.py tests/test_dojo_commitment_recovery.py --basetemp="$(mktemp -d /private/tmp/d480.XXXXXX)"
```

Desktop passed 634 tests and its production build with the existing chunk-size advisory. The separate working tree also contained unrelated reminder changes. No merge, release installation or household permission changes were made.
