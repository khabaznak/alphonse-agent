# Flo review of Dreaming integration selection

**PASS for scripted harness mechanics.** Real model judgment and live service performance remain unverified in this review. The decision covers the working tree on 427fbc8f with dreaming.py SHA-256 prefix 14c6f409fc46 and dream_sources.py 8a0fba8055e3. It does not grant provider or behavior approval.

## Evidence

Ran tests/test_dream_sources.py and tests/test_dream_integrations.py alongside two disposable daemon probes through the Dreaming settings and tick paths. 16 passed and the explicit live model test skipped in 7.13 seconds. Simulated provider responses, scripted decisions and no user intervention. The probes used one owner record, a fixed Monday at 22:01 UTC, two due scopes with seven days of history, and an unselected Gmail account. Calendar returned an incomplete empty result for “ensayo”. Only Outlook availability differed between probes.

| Authorized reads | Observed sequence | Model calls | Synthetic tokens |
| --- | --- | ---: | ---: |
| Calendar | Calendar incomplete, study | 2 | 26 |
| Calendar and Outlook | Calendar incomplete, Outlook count 42, study | 3 | 39 |
| Local only on next tick in both cases | Study without external evidence | 1 | 13 |

Gmail was never offered. Each study produced zero suggestions. A third tick did not replay either review. The scripted router counted 13 tokens per call. Actual cost, inference latency and the quality of source choices cannot be inferred from these counts.

## Scores and recommendations

- **Necessity 2/2.** Keep scope grouping by lookback and account grants, explicit consent, dispatch checks, commit checks and reservation in dreaming.py. Equal windows with different permissions stayed separate. Tests also exercised denied selection and revocation during a read. Keep read-only projections in dream_sources.py. The simulated wires showed that matching a term locally avoided sending it as a provider query.
- **Model discretion 1/2.** Keep the option to finish without a lookup and to follow evidence to another authorized source in dreaming.py::_explore. The single attempt per source bounds repeated scans, but an empty, incomplete or failed attempt also exhausts that route. Test a second local term over the same permitted projection in a disposable run before changing this constraint. Retain the simpler rule if the alternative adds exposure or calls without improving verified suggestions.
- **Feedback and control 1/2.** The next decision saw incomplete Calendar coverage and could choose Outlook. It could neither recover more Calendar coverage nor see the running usage total. Keep dreaming.py::_report. The first build (3344e6c62552) lost the incomplete status after the next local review. On rerun both probes preserved the weekly Calendar warning and usage beside the daily result. The integration test suite also covered incomplete Gmail with and without an alternate lookup and an immediate finish with zero reads.
- **Outcome and cost 1/2.** Isolation, no replay and one additional decision for the additional read were verified. A single source attempt may involve multiple provider requests. Measure those separately from model calls. Compare the same fixture on supported primary and fallback models with a missed literal, an unavailable connector and an irrelevant-source control. Hold grants and budget fixed. Check whether recovery improves grounded suggestions without increasing unnecessary reads or turning partial coverage into a claim of absence.
