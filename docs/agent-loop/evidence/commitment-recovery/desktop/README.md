# Desktop commitment review rehearsal

The implementation run used the full Desktop React App in headless Chrome with a disposable profile. The [fixture](../../../../../desktop/test-fixtures/commitment-review.tsx) intercepts Tauri requests in memory. It supplies fictional records for Jo and a separate household member, Max. No installed app, daemon, provider, message delivery, household database or model was used. The run consumed zero model tokens and made no paid calls. Daemon authorization, durable receipt handling and clock behavior need their own integration evidence.

## Rehearse

From the Desktop directory, start Vite with `./node_modules/.bin/vite --host 127.0.0.1 --port 14540 --strictPort`. Open `/test-fixtures/commitment-review.html` on that server in a disposable browser profile. Reload to reset records. Use the query options below for individual states. The default page includes a missed monthly library pickup, an unsupported recurrence, a paused schedule and two historical notifications. The simulated dates are fixed.

## Observations

The Playwright rehearsal passed at 1280 × 900 and 390 × 844. Each pair of screenshots uses the viewport width as its filename prefix. Both runs finished without uncaught browser errors. At capture time we checked the document, review dialog, rows, warning, preview, and Work content for horizontal overflow. No overflow was detected.

| Path | Observation | Captures |
| --- | --- | --- |
| Open Conversation, then Work | A single private warning links to review. Two risk items are separate from history and unrelated input requests. The warning also appeared with `?case=offline-model`. | warning, work, review |
| Press Enter on Library pickup and preview replacement | The first Tab reaches Leave unchanged. Enter returns focus to the original row without submitting. The new preview names the Desktop delivery limit, local recurrence, first occurrence and past-delivery uncertainty. Confirming updates the list and receipt. | replacement, result |
| Inspect Water the garden | Unsupported recurrence offers cancellation with history. Replacement is unavailable. Cancelling removes the last urgent item and the warning. | cancel |
| Review the two historical notices | The ambiguous recipient has no action. The eligible notice shows an archive preview without sending. After confirmation all three changes appear in history. | protected, archive, history |
| Escape, change scope to Max, then restore visible work | The review link disappears for Max. In schedule history the suspended legacy piano job has no Resume or Remove button. The review button opens its own record. | member, paused |
| Open Work with `?case=empty` or `?case=quiet` | Empty review explains that nothing needs review. Historical and paused items alone produce no urgent warning. | empty |
| Preview and confirm archive with `?case=conflict` and `?case=revoked` | No success claim on changed evidence or lost access. Lost access clears details and offers a new check. | conflict, revoked |

The first rehearsal exposed a missing project catalog in the fixture, a keyboard focus race, and an overlong compact preview. The final run followed fixes for all three. The [focused tests](../../../../../desktop/src/CommitmentReview.test.tsx) also exercised double submission, mismatched readback, stale selection, late owner responses and warning suppression. Those tests and the existing AttentionWorkspace suite passed together with 18 tests. This record covers implementation checks. Instructors and the independent Tester report separately.
