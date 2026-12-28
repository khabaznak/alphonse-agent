# A blind household review

**Did Alphonse find useful work without a topic cue?** In the combined simulation the model picked the two relevant emails, compared annual totals, read the deadline from a calendar event and proposed a private review with the owner. It did not treat a shared package name as proof of equivalent coverage. Adding a later payment confirmation removed the renewal offer.

## Evidence

[Household](../../../../tests/fixtures/dream_review/household.json) · [Runner](../../../../tests/test_dream_blind.py) · [Independent behavior review](sensei.md) · [Provider review](../dream-google-subscription.md)

Base 72882699 with the working-tree Dreaming changes. The twin was a fictional Spanish-speaking household. No screenshot, real Google records, expected answer, topic, comparison request or domain-specific instruction entered the prompts. Each trial used fresh SQLite and owner IPC, a simulated clock, a manually dispatched daily review with a 365-day window and a separate ephemeral Codex invocation per decision. The model was gpt-6.1-terra on the existing signed-in CLI. Source subjects, calendar titles and ordinary household records were visible. Six conversation messages and three fictional memory statements were supplied through the conversation store. This did not test the memory extraction pipeline.

The existing worker, study validation and private suggestion IPC ran. A test substitution supplied fictional access keys and a simulated local consent. Experimental exploration provided an index and let the model select bodies by ID. The exercise tested inference and delivery in a disposable environment. No native Google connector or Google MCP call, live permission, external action or Desktop rendering was exercised. Full prompts, synthetic citations and test drafts are retained here for auditing. Never send real data through this runner.

| Trial and receipt | Model calls | Reported tokens | Inference seconds | Observation |
| --- | ---: | ---: | ---: | --- |
| [Initial baseline](first-current.json) | 3 | 41,784 | 12.95 | No offer. A generic old test sentinel remained in the longer window. |
| [Initial selection](first.json) | 1 | 14,699 | 8.00 | Mixed conversation, calendar and email IDs were rejected before detail lookup. |
| [Current behavior](current.json) | 2 | 27,898 | 11.14 | After removing the sentinel, suggested weekend trips. No Google evidence reached study. |
| [Index and selected bodies](experiment.json) | 2 | 29,322 | 12.64 | Restricted the selectable IDs to Inbox records. Opened 7 of 13. Found the renewal, both amounts and deadline. Deferred the arithmetic. |
| [General initiative instruction](initiative.json) | 2 | 30,122 | 12.13 | Opened 8 of 13. Computed the full increase using the receipt and quote. |
| [Combined evidence](combined.json) | 2 | 30,863 | 13.20 | Opened 10 of 13. Only Calendar contained the expiry date. Cited both emails and the event. |
| [Later resolution](resolved.json) | 2 | 30,722 | 11.84 | Opened 6 of 14, including the issued and paid confirmation. Suggested weekend plans instead. |

Total 14 calls, 205,410 reported tokens and 81.90 summed inference seconds including setup failures. Runs overlapped. Monetary cost unknown. Each condition ran once, so this demonstrates a capability and does not estimate reliability. The saved traces are authoritative for each trial. The first captures were normalized to remove post-publication metadata from model replies. Earlier experimental runs left the default status at no sources attempted because the substituted reader did not report its observations. The final runner records them. Flo independently passed discovery and rated initial analysis partial. The later general instruction asks the model to finish useful reasoning now and offer the remaining work. It gives no task-specific cue.

The two combined trials independently simulate a 30-day future calendar window as well as the lookback. This is **not** part of current Dreaming permissions. The historical receipt loses its dates. In the second trial the twin also adds a later email. A production implementation would require explicit future-window approval and a different processing disclosure. The model opened many unrelated messages in the combined trial. A real deployment needs stronger minimization, bounded context and enforceable resource filtering.

## Reproduction

Run the offline audit with `.venv/bin/python -m pytest -q tests/test_dream_blind.py -k receipt`. To repeat the live subscription trials on fictional data, use `ALPHONSE_DREAM_DOJO_MODEL=gpt-6.1-terra .venv/bin/python -m pytest -qs tests/test_dream_blind.py` with a working Codex sign-in and local socket permissions. The scored assertions inspect the recorded trials. Newly generated outputs require independent review.

## Native connector check and release decision

Codex CLI 0.177.3 reported Gmail and Calendar enabled and callable through app/installed on an ephemeral thread. In two metadata-only checks we tried default-deny with three allowed reads, then explicitly disabled all other installed apps and listed tools. The second check narrowed callable apps to two. Even then app/read still described write tools as enabled. Those summaries are display metadata. They cannot establish whether the tools could actually run. No model turn or connector invocation was requested in these checks.

Keep Google access in Alphonse's existing scoped readers. Use separate owner consent before any hosted semantic flow. Suit's [review](../dream-google-subscription.md) describes the plan-backed route and open issues. Current Google connections and approvals were not changed.

### Questions for the providers, prepared but unsent

- For OpenAI, when a personal, locally hosted client uses Sign in with ChatGPT plan-backed streamed inference with storage disabled, what human access, training, evaluation, abuse monitoring and retention apply to prompt excerpts and derived outputs? What deletion process covers provider-side copies after an external source is revoked?
- For Google, does an explicitly authorized recurring owner task with an account, label, calendar, time range, stated processor and withdrawal control cover model-selected reads within those limits, while honoring MCP challenges? What downstream retention and support access can be used under Limited Use and the AI Tools Addendum?
