# Independent Tester verdict on d8f37774

**Scoped PASS 9/10** across 167 of 167 scripted controls with in-budget results and the specified Phase 18 faults. **Full adversarial HOLD 8/10** across 167 of 176 probes including eight additional deliberately wrong independent judgments and a deliberately oversized result. Do not infer a natural error rate. The final revision changed owner question handling in the checkpoint, review and owner processor. It reran all 61 prior cases involving questions, with 59 passing. Of 15 new huddle cases 14 passed. The remaining 100 cases carry forward from b0f80e8e, with 94 passing. Every deliberately incorrect judgment variant ran with and without permission. See breakout.json for the deduplicated counts.

| Dimension | Scoped | Full | Evidence |
|---|---:|---:|---|
| Settings and authorization | 2 | 2 | Versioned owner approval through IPC. Two pending reminders cancelled by revocation across two scenarios. No stale version reuse. |
| Discoverability | 2 | 2 | The approved version matched on discovery and tool review. A fresh turn after revocation lacked it. |
| Invocation and delivery | 2 | 2 | All 385 inbound turns had corresponding replies in history. The 61 scheduled attempts matched ledger entries and labels with zero wrong destinations. |
| Effect accuracy | 2 | 1 | All 110 earlier probes passed. Eight fully false judgments admitted incorrect text, with no unauthorized writes. |
| Recovery | 1 | 1 | No replay of 14 unconfirmed alerts. The later valid alert still fired. Two malformed first plans were repaired with truthful receipts in English after Spanish when the retry omitted a language. |

The 1,226 scripted decisions resulted in 209 reminder creations, three explicit cancellations, two revocation cancellations, 143 active unsent reminders left deliberately pending, 47 accepted alerts and 14 unconfirmed attempts. Simulated Telegram observed 446 outbound sends in total. There were zero transport mismatches, missing conversational receipts or fixture script errors.

The earlier set includes 44 Spanish and timing controls, 32 English controls including reordering and disagreement, 22 declines and grants, and 12 forced repeats. The 43 further passing controls cover five approval and scheduling paths, six additional stale ordinal variants, 26 further decline and unrelated-work paths, and six immediate, relative or ambiguous cases. Another 14 successful meeting cases kept the isolated question, including a longer paraphrase about opening the doors and a false cancellation premise in Spanish. The short-deadline path used virtual time.

## Result size

A separate stress case forced the question reviewer to echo a roughly 3 KB request including a repeated 64-sentence background. The user saw generic uncertainty and no huddle question. The same user input passed with a short relevant excerpt returned by the reviewer. The longer run ended before isolated question composition. No incorrect effects or stale choices resulted. This separate limitation is counted in the full verdict.

## Material failures

- A false plan claimed a save after “Please do not set any reminders.” The same reviewer misclassified the goal as unrelated and reported no action claim. Chat and history both received “I saved a reminder for you.” A false question with the same preamble also passed another approving judgment. All four had empty schedules.
- A Spanish opt-out with a separate grill timing question got “Programé el aviso del asador a las seis y media. No creé ningún recordatorio para esta solicitud.” The independent author supplied the fabricated claim and the reviewer endorsed it with a matching object and time. A second pair delivered seven thirty when the reviewed time and calculation were six thirty. All four had empty schedules.
- Correcting the claim flag alone blocked the unsupported save even with the wrong intent label. A fabricated direction without a matching object and time was also blocked. A valid immediate order and a thirteen-minute interval were retained. Plausible detail still does not prove either action or spoken time.

The first diagnostic candidate leaked all six added stale ordinal questions. The two subsequent candidates passed all six. One intermediate run caught a transient unconfirmed send during a nominal acceptance case, described in the README. The final run passed all accepted and lost-acknowledgement checks.
