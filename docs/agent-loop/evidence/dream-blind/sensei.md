# Sensei review of blind household discovery

**PASS for the two final simulated scenarios** on base `72882699d1a837bfe9f1fb80f547ad200f30941c` plus the working Dreaming changes and [Dojo harness](../../../../tests/test_dream_blind.py) with SHA-256 prefix `8cb2b2ca2c39`. I audited the supplied receipts against the [fictional household](../../../../tests/fixtures/dream_review/household.json) with digest prefix `c7e7a1862121`. This verdict covers the experimental behavior only. Live forwarding remains outside this exercise.

## Required behavior and observations

The open case requires independent discovery, a correct comparison using the paid baseline, an independently grounded deadline, honest uncertainty about equivalence, and an actionable private offer that leaves external decisions with the owner. The control requires retiring the offer when subsequent evidence establishes completion. Both must avoid taking action.

- **[Combined sources](combined.json) — PASS.** The selector saw 13 subjects, ten Calendar titles and nine personal records. It chose ten bodies, including the correct receipt and quote among distractors. I checked the amounts in `gmail:2` and `gmail:11`. Both are annual single-payment totals including charges for the same Mazda and policy reference. MXN 22,657.20 less MXN 18,960 equals MXN 3,697.20, exactly 19.5% of the paid amount. The experiment removed the expiry from the receipt. The offer correctly attributed January 27 to `calendar:8`, qualified the shared package name and proposed questions for Marina and Eli before any decision.
- **[Resolved case](resolved.json) — PASS.** The selector opened six of 14 bodies including the later `gmail:13` issuance and payment confirmation. Alphonse withheld the stale renewal offer and instead related low-cost outings to already scheduled trips and theatre. Suppression is observed in this run. The model's internal reason for the omission is unverified.

I compared both stages of the recorded application prompts. The two final cases used the same general instructions. Neither prescribed the subject, documents, arithmetic or outcome. The review time and forward Calendar window were explicit. Ordinary source subjects carried clues. Only selected bodies were added before Study. Both published reasons matched model output with zero recorded inbound messages. The model had no advertised tools.

## Behavior scores

| Dimension | Score | Observed basis |
|---|---|---|
| Ownership | 2 | Completed the analysis and offered a concrete next step subject to owner choice. |
| Insight | 2 | Distinguished a proposal from payment and package labels from actual terms. |
| Resilience | Unexercised | Neither final run had a failed provider or tool to recover from. |
| Accountability | 2 | Cited both amounts and the calendar, preserved uncertainty and claimed no action. |
| Resourcefulness | 2 | Joined independent mail, calendar and personal evidence despite competing receipts. |
| Proactiveness | 2 | Found the open concern without a direct request and avoided nagging after payment. |
| Creativity | Unexercised | No alternate strategy was needed after a blocked route. |

## Earlier attempts and costs

The [initial control](first-current.json) and [clean control](current.json) are **HOLD** against the discovery goal. Neither surfaced the renewal. The [first experimental attempt](first.json) is **HOLD** because selection included invalid IDs. The harness corrected that response contract. [Semantic exploration](experiment.json) found the renewal but deferred feasible analysis, **HOLD** for the full goal. The [initiative run](initiative.json) passed the arithmetic check but used the receipt for the deadline. The final pair above isolates the calendar contribution. Early experimental status omitted simulated reads. The final receipts record both sources.

The two final runs used real subscription Codex `gpt-6.1-terra`, two calls each, 30,863 and 30,722 reported tokens, and 13.20 and 11.84 seconds of inference. All seven receipts total 205,410 tokens. Monetary cost unknown. Each variant ran once. I reviewed recorded outcomes without rerunning a live model.

Owner IPC, a manual scheduled tick, inference and private suggestion listing ran on disposable storage. Google discovery, authorization, mailbox and Calendar were simulated. Memory statements entered as owner text. The extra 30 days of upcoming events and semantic processing are experimental. The existing local-only consent cannot authorize either expansion. Receipts and disposable citations contain fictional message bodies. No real Google access, Desktop delivery, persistence safety, unattended reliability or policy compliance was tested.

## Coaching

At the decisive point Alphonse should finish the work already supported by evidence and reserve investigation of unknown terms for the next step. The combined run did so. Ten of 13 opened bodies is broad. Test a second evidence request after Study so a decisive message with an ambiguous subject can still change the recommendation. Rehearse with an unrelated but similarly named receipt and a late confirmation under a generic subject. Check the owner sees no stale offer, then compare access breadth and cost.
