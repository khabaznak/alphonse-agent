# Flo review of recurring Google analysis

**PASS for explicitly approved recurring window review on synthetic data.** Adaptive Google source selection is absent in this mode. The model decides whether the records justify a suggestion after the host has read each approved Google source. No conclusion here authorizes real transfers or replaces provider or behavior review.

Reviewed base de017685 plus working tree SHA-256 prefixes for dreaming.py 62ba9cb7, dream_study.py 2a097307, dream_sources.py 3385fb91, dream_schedule.py d1cdf7cd and dream_access.py 9f918c9d. These matched the copied rehearsal tree. The live log does not record the model identifier or file hashes at dispatch.

## Observations

I independently ran tests/test_dream_plus.py and tests/test_dream_sources.py with live inference disabled. 31 passed and 3 opt-in tests skipped in 6.19 seconds. Owner IPC, disposable accounts, scripted inference and simulated Google wires exercised separate consent, mixed scopes, decline, source choice by the owner, expiry, dismissal and revocation during and after inference. The tests rejected a draft action and checked both Dreaming tables for the private marker and finding.

I inspected the coordinator's live.log from the synthetic subscription rehearsal of test_subscription. Three tests passed in 40.39 seconds with no manual intervention recorded. Each used owner IPC, a scheduled tick, one ordinary study and one private Codex review without tools. Catalog, account labels and Google review were substituted. No real Google access was exercised. The 365-day scope and fixture were shared. The last case added a confirmation. The assertions check dispatch and absence of drafts. I assessed the responses separately.

| Synthetic evidence | Observed private result | Total reported tokens |
| --- | --- | ---: |
| Open, 250 characters | Identified missing coverage and prior amount. Avoided comparing limited coverage with a different proposal. | 29,010 |
| Open, 350 characters | Calculated 22,657.20 less 18,960 as 3,697.20, or 19.5 percent. Offered a review. | 29,197 |
| Paid, 350 characters | No private card after the later issuance and payment confirmation. | 29,155 |

The preview lengths are fixture slices. The stub always reports complete coverage. This demonstrates sensitivity to visible evidence. It does not measure the production reader's clipping, fallback models, cross-day repetition or suppression of ordinary offers.

## Harness decisions

- **Necessity 2/2.** Keep separate revision-bound approval, mode in the schedule grouping key, dispatch checks, in-memory private cards and the no-draft boundary in dreaming.py. A counts-only approval failed to authorize recurring analysis. Revocation removed access. The consent text in Dreaming.tsx discloses unrelated records across the window.
- **Model discretion 1/2.** Keep the option to produce no offer in dream_study.py. The resolved control used it. In dreaming.py the hosted loop reads all approved Google sources even if the first one suffices. If targeted exploration is desired, compare an optional source choice against this baseline using both a local lead and a clue discoverable only in Google. Measure missed opportunities and transferred records before changing the default.
- **Feedback and control 1/2.** The private review sees dated evidence and coverage flags. It cannot recover omitted older rows or longer snippets during the run. Keep host limits and uncertainty guidance. Test partial coverage with a decisive older correction, report which period was reached and offer a narrower authorized review where useful. In _clean_private the digest extends through the current time. Test an unrelated later Desktop message beside a material correction before relaxing invalidation. An unrelated message can currently erase an unseen card.
- **Outcome and cost 1/2.** The two-call split protects the ordinary ledger from Google data. The ordinary study consumed 41,792 input tokens across 87,362 total reported tokens, and the private study saw local context again. Test the value of repeating the ordinary study on unchanged local evidence while retaining the independent private review. Compare ordinary suggestions, duplicates, latency and usage with the same model and supported fallbacks. Keep the split unless a cheaper route preserves those outcomes and isolation.
