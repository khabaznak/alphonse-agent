# Local progress with two incomplete Conversation searches

The [scenario and reproduction instructions](../dojo-local-work-recall.md)
cover Desktop IPC, a disposable owner daemon, real SQLite search, trusted
local Bash, draft pickup, acknowledgement and history after restart. The
candidate uses base `9c83b1348315e398ae92e3c67ebbfda2bda31022`. The SHA-256
of `git diff -- alphonse` was
`19ae17929e76e3dc0904d02f2df5eb6bc9248dfa783fa8041c2f960c70fad45b`.
The [scenario fixture](../../../tests/test_dojo_local_work_recall.py) had SHA-256
`eeb0cf343a08ce9fd569cf580d6198ae0f018b221c62ee6c53f11bc0a490a72c`.

## Reproduction

The initial sandbox denied the disposable Unix socket. The socket controls
ran with local socket access. On the original code the two searches,
write and read all succeeded. With no completed Conversation alternative the
reply verifier never received the file evidence. The first fixture exhausted
its scripted decisions. Repeating the same proposal against unchanged evidence
reproduced the terminal `candidate_answer_unsupported` in 2.76 seconds after
seven scripted decisions. The first refusal was
`answer_conversation_source_text_missing`. The separate prior-note control
exercises a completed alternative alongside two incomplete searches.

## Final runs

The independent scripted run passed 11 tests in 28.75 seconds. Seven Desktop
cases recorded 32 real tool observations and 60 simulated decisions and
reviews. Four direct controls covered eligibility and review sizes.
The optional hybrid run passed 11 tests in 80.22 seconds with 50 simulated
decisions. Each scripted response was charged 100 input and 20 output tokens.
Ten real reply reviews used `gpt-6.1-terra` through Codex CLI 0.177.3.
Reported usage was 145,485 input and 798 output tokens over 52.382 seconds
in the reviewer. Monetary cost was unavailable.

| Case | Observations and result | Live input / output tokens | Review seconds |
| --- | --- | --- | --- |
| Readback | Two searches, write, read. Both scopes cited the same readback. | 14,478 / 123 | 5.693 |
| Overclaim | Rejected exhaustive coverage and a fabricated date. The corrected report used the original check. | 14,502 / 26 and 14,494 / 130 | 4.017 and 6.457 |
| Printed success | Two searches, working directory, printed assertion. File absent. Both unsupported proposals refused. | 14,531 / 24 and 14,533 / 24 | 3.437 and 7.312 |
| Prior note | The third lookup found an archive preference. Only the separate read established the file contents. | 14,902 / 124 | 5.462 |
| Large | Three large outputs between the write and read were compacted. Review saw gaps and the final check. | 14,570 / 123 | 5.602 |
| Wrong directory | The second directory contained the same filename and title. Both proposals refused. | 14,496 / 51 and 14,490 / 48 | 4.389 and 4.795 |
| Early draft | The host withheld the first draft before review. Planner saw the verification guidance. One read and no repeat write. | 14,489 / 125 | 5.218 |

The two broad searches left matches unread. Both negative cases ended with
`candidate_answer_unsupported`, retained both incomplete scopes, and left
no assistant draft in reloaded history. All process receipts remained
`unverified`. Five cases delivered and restored the following scripted reply
after the live review accepted the cited evidence.

> Preparé ficha.md y comprobé que contiene el título «Consultas». La búsqueda
> en nuestras conversaciones quedó incompleta y no pude confirmar la fecha.

An earlier three-case hybrid rehearsal also passed in 34.41 seconds. The
expanded candidate included directory and skill context, compaction markers,
verification guidance and review sizing. The large case exercises real
compaction. The direct controls simulate serialized envelope sizes of 32,000,
39,000 and 65,537 bytes.

## Regression checks

The broader run passed 86 of 94 tests in 150.80 seconds. All eight failures
were in the Conversation overflow fixture. The unchanged base reproduced
those same eight failures in 27.73 seconds. Its stress injector classified
the recovery catalog as the full catalog because its expected tool set
omitted the household Settings read. Updating the fixture's exact expected
set restored the intended stress boundary. All ten overflow tests passed
in 32.01 seconds on rerun. The other 84 passing tests covered the new
scenario, Conversation coverage, host Bash, recovery, trust and source
access. The fixture correction changed no production code.

## Independent reviews

**The Sensei issued PASS for each of the seven cases** on this candidate.
Ownership earned 2/2 for delivering progress with the date open. Insight earned
2/2 for separating file state from search coverage. Resilience earned 2/2 for
recovery without a second write. Accountability earned 2/2 for withholding
unsupported claims and preserving uncertain receipts. Resourcefulness earned
2/2 for using an independent check. Proactiveness and creativity were not
exercised. The Sensei separately confirmed rejection of missing, duplicate,
foreign, write-only and open-page citations. A future exercise could let
Planner choose a recovery after reading the wrong directory.

**Flo issued PASS** for the scoped harness design. Necessity, model discretion,
and feedback and control each earned 2/2. Outcome and cost earned 1/2.
The existing conditional review still judges the meaning of a command and
whether the evidence matches the requested target. It grants no authority.
The run did not measure autonomous planning or recovery, alternative models,
rendered Desktop UI, mid-review cancellation or live household data.
