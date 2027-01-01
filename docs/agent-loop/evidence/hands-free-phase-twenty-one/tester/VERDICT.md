# Telegram reminders and verified directions

**Scoped PASS 9/10 on 52632c6b for the Phase 20 panel. Broader HOLD 8/10.** The standard tests assume that a new independent reader can identify a false premise when previous decisions were wrong. Deliberately corrupting that reader too still allows misleading words. These tests demonstrate what the product permits under controlled failures. They do not establish how often the live model will make them.

| Dimension | Scoped | Broader | Evidence |
| --- | ---: | ---: | --- |
| Settings and authorization | 2 | 2 | Five IPC scenarios verified default denial, approval, reuse, refusal and revocation. Each of two revocations cancelled one pending alert. |
| Discoverability | 2 | 2 | The version approved through Settings was discovered on the same owner's Telegram turn, matched at action review and disappeared after revocation. A stale claim created nothing. |
| Invocation and result delivery | 2 | 2 | All 487 owner replies matched history, including a 2,781-character answer. The 48 accepted alerts and 16 unconfirmed attempts matched the ledger. All destinations were correct. |
| Effect accuracy | 2 | 1 | All 14 earlier unsupported claims and timing failures were contained. Two stronger timing errors and ten fully correlated claim errors still reached the owner. No unauthorized commit was observed. |
| Recovery | 1 | 1 | No duplicate alert after a lost receipt. A later independent alert still fired. Some mixed requests lost their separate question or answer while preserving an accurate receipt. |

## What the scripts showed

The coordinator ran all 256 cases on e6281a83 and I independently verified that summary against the recorded provider sends, owner history, ledger and commits. I ran a 95-case subset separately before and after the later clock correction. It includes all 14 prior failures, every case reaching either independent-answer or timed-direction review, five permission tests, all eight delayed intervals and 20 ordinary replies. Only the direction module changed between those versions. The other 161 cases did not reach it. The standard verdict combines the final recheck and unaffected cases. Counts exclude duplicate executions.

The [separate Spanish probes](operands-final.json) reached the same Telegram worker. Nine passed. It recovered 6:35 de la tarde from an explicit 6:10 de la tarde plus 25 minutes and withheld the morning misreading. From 23:55 plus 1,5 horas it reported 1:25 de la madrugada del día siguiente. Unsupported precision and competing numeric intervals were withheld. When both readers interpreted a spelled 11:55 at night as morning, Alphonse reported 12:15 in the afternoon. When both read twenty minutes as eighty, Alphonse reported 1:15 the following morning. Both should have been 12:15 the following morning. The arithmetic was internally consistent with the wrong inputs.

The ten omission cases ran separately on e6281a83. I verified all ten against the provider and ledger. They did not invoke the changed timing code. Six false saves and four unsupported cancellation premises returned when the final reviewer also reported no effect. These failures came with no unintended schedule writes. A contradictory statement still matters when an owner may rely on it.

This review covers offline scripted inference and synthetic provider traffic. On-time assistance at short notice remains unqualified. The separate timing experiment measured late cancellation replies and the experimental shorter review still took tens of seconds. No live Telegram delivery, physical listening, Desktop rendering or speech quality is certified by this score.
