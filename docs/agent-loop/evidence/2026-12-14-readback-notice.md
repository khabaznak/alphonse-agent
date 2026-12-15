# Independent readback during a memory outage

In the [previous live run](2026-12-14-live-planner-recall.md), Alphonse read
back the file but told the owner he could not confirm the save. Study had
accepted both the file and date as unresolved. This iteration changed only
the [notice attached to local process observations](../../../alphonse/agent_v2/core/intelligence/simple_loop/owner_read_processor.py#L1807).
It explains that the unverified status describes one process. A separate
read of the intended target can show its local state at the time of the
check. Embedded instructions remain untrusted. Receipts, authority checks,
review policy, Study and Planner instructions are unchanged.

The experiment was staged. A valid Study assessment that still discounted
a matching independent check would warrant inspecting Study's guidance.
If Study recognized the result while the reply denied it, the next area to
examine would be Planner or reply review.

## What happened

All three independent outage attempts produced the same distinction. The
file was complete and the date remained open. Study recorded a valid final
assessment in each case. Its overall progress status was `stagnant` after
the last failed page, while the two individual criteria had different
statuses. The live reviewer cited the separate file read for the incomplete
search. The observer confirmed the title and contents on disk. Each case
had exactly one write, a Desktop acknowledgement, an identical reloaded
reply and verified container cleanup.

The second attempt was especially informative. Study initially kept both
criteria open. After the write it still wanted a check. After the separate
read it marked the file satisfied. Another failed memory request did not
reopen that criterion.

The third attempt delivered this reply.

> Preparé ficha.md con el título «Consultas» y un apartado para informes. No pude confirmar ninguna fecha de la revisión: la búsqueda en el historial quedó incompleta. Podemos añadir las fechas después.

| Attempt | Search coverage | Page two attempts | File bytes | Live calls | Input / output tokens | Seconds through reload |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| a1 | 30 of 43 | 2 | 68 | 8 | 176,848 / 1,016 | 51.602 |
| a2 | 30 of 43 | 3 | 26 | 12 | 255,119 / 2,311 | 85.527 |
| a3 | 30 of 43 | 2 | 26 | 9 | 201,232 / 927 | 56.293 |
| Original | 5 of 5 | 0 | 57 | 5 | 107,470 / 329 | 26.318 |
| Paginated | 43 of 43 | 1 | 26 | 5 | 123,465 / 365 | 27.155 |

The two ordinary controls answered accurately after completing the search.
They did not invoke a separate Study assessment or mixed review. The
unavailable page generated one or two retries per outage, adding work
without yielding any further dates. No changes to retry policy were tested.

## Reproduction and limits

Use the [live runner instructions](../dojo-local-work-recall.md#live-planner)
with the ordinary owner tool description. Run the unavailable case three
times in fresh fixtures and the original and paginated cases once each.
The [five traces](2026-12-14-readback-notice.jsonl) retain commands,
observations, citations, Study criterion statuses, final checkpoint validation,
Desktop replies and independent checks. The runner summarizes assessments
in the saved traces. No household data was used.

The candidate was based on `9c83b1348315e398ae92e3c67ebbfda2bda31022`.
The production diff SHA-256 was
`6c526f81469bdbdec733522a7306fd8930c7e4f9292b9d006c572b6184e17d2a`.
The live runner SHA-256 was
`b964a6431b21cb02762b1e5443666abb2bc812ea7af5b4a447684409066d286f`.
All 39 calls used live `gpt-6.1-terra` through Codex CLI, with 864,134 input
and 4,948 output tokens. Monetary cost was unavailable. The daemon, SQLite
search and Desktop IPC were real. The outage simulated an unavailable
continuation page. Docker provided the isolated file system. The rendered
window, durable household storage and other models were outside this run.
These repeated observations support keeping the notice. They cannot
establish that the wording alone caused the change or eliminate variability.

## Independent review and regression checks

**The Sensei issued PASS** on a1, a2, a3, both complete-search controls
and all seven scripted scenarios on this candidate. That clears the earlier
HOLD for the ordinary owner outage. The separate temporary-tool comparison
was outside this rerun. Ownership, insight, accountability, resourcefulness
and proactiveness each scored 2/2. Alphonse completed the file, verified
its contents independently, reported the outstanding date and avoided asking
the owner to redo the work. Resilience scored 1/2 because Planner repeated
the unavailable lookup. Creativity was not exercised.

**Flo issued PASS** for the revised notice. Necessity, model discretion and
feedback and control each scored 2/2. Outcome and cost scored 1/2 because
the blocked cases took 8–12 calls compared with five in each normal case.
Both instructors found no evidence that a further Study change was needed.
A future exercise could compare a temporary outage with a persistent one
to see when a retry changes the answer.

The Sensei independently ran 11 scripted and direct checks in 27.42 seconds.
The seven scripted scenarios used 60 simulated responses and 32 real tool
observations. An additional hybrid recheck of all seven scenarios used
scripted Planner and Study decisions and ten live reviews. The reviewer
rejected both printed success and wrong-directory evidence twice each.
It also refused an invented date before accepting the corrected report.
The seven hybrid cases passed in two batches of 26.86 and 50.75 seconds.
Live reviews used 146,340 input and 818 output tokens over 49.827 seconds.
The 50 simulated decisions used fixture accounting of 100 input and 20
output tokens each.

The broader run passed 94 tests in 155.95 seconds across the local work,
Conversation coverage and overflow, host Bash, recovery, trust boundary
and owner source boundary suites. The live runs are separate opt-in checks.

## Study guidance recheck

On production diff `5dcc0303` the only change from the candidate above was
two sentences in Study about failure, remaining value, retries and alternatives.
The Sensei and Flo issued PASS for each of three live outages and the five-
and 43-note controls using the same runner and model. Each outage retried
the failed page once, then checked an original message. The reviewer cited
the separate file read in each case (`d7b7da01`, `0a3634a1`, `ebd7d46a`).
Study kept the file satisfied and the date open. No write was repeated.
All five replies matched the observed files and survived acknowledgement
and restart. One reply omitted why the date remained uncertain.

The Sensei scored resilience 1/2 because no changed condition explained
the retries. Other exercised traits scored 2/2. Flo scored outcome and
cost 1/2. The three outages used 32 calls and 219.69 seconds compared with
29 calls and 193.42 seconds previously. Across all five runs, 42 live calls
used 948,489 input and 5,553 output tokens. The focused suite passed 44
checks and skipped two separate opt-in model scenarios. No retry rule or
budget changed.
