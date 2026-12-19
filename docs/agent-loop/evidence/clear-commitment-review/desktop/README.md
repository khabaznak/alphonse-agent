# Clearing old records from review

**Critic PASS, 10/10** for the rendered Desktop flow on December 19, 2026.
Usability, visual consistency, understanding the owner's goal, accurate
feedback and recovery guidance each scored 2/2.

I used Playwright CLI and an isolated Chrome 159 profile on macOS. I opened
Alphonse’s work → Review commitments in the [Desktop fixture](../../../../../desktop/test-fixtures/commitment-review.tsx)
at 1280 × 900 and 390 × 844. The Tauri bridge ran in memory. The local
candidate used base `38522dfa`. The following command produced
`eafd439824407d74ea9fa10ce14f01fdfb673e04b4ad5eb2efe001da931c2cf8`.

```sh
shasum -a 256 desktop/src/{CommitmentReview.tsx,commitment-review.css} desktop/test-fixtures/commitment-review.tsx | shasum -a 256
```

Both widths passed the following checks.

- In `?case=backlog`, [one warning](1280-start.png) was visible by default.
  Expanding [Other records](390-other.png) revealed five protected notices
  and three old schedules. One current decision was easy to spot. Keeping
  this group closed by default follows [Hick’s Law](https://lawsofux.com/hicks-law/).
- Tab reached [Clear from review](390-detail.png) on the first notice.
  Enter cleared it. Tab reached Undo, which restored it. Tab and Enter
  also activated [Clear all 8](1280-bulk.png). One warning remained.
  Undo brought all eight records back. Clearing again, pressing Escape
  and reopening showed the one warning and collapsed History.
- History retained the eight records. Restoring a paused schedule returned
  [one record](390-restored.png) to Other records. I cleared it again.
  Dismiss warning, Undo, dismiss and reopen left [no rows](390-quiet.png).
  Restore warning brought back the one unconfirmed reminder. Back from
  a protected record returned focus to its original row.
- In dark mode, a conflict at [compact](390-conflict.png) and
  [desktop](1280-conflict.png) widths retained both warnings and the three
  older records. Jo could review the latest list and try the action again.
  Revoked access at [compact](390-revoked.png) and [desktop](1280-revoked.png)
  widths withheld the review content even after Refresh review. Neither
  case claimed success or directed Jo to an unavailable section.

The first pass found a misleading History label on notices already in Other
records and plural wording for a single row. The second pass verified both
corrections and repeated the interactions above, scoring 9/10. Revoked
access still suggested opening unavailable groups. The third pass scored
9/10 after that advice was removed. Conflict guidance still referred to
History when empty. The final version refers to the latest records instead.
I rechecked both error conditions
at both widths for the final candidate. No horizontal overflow
appeared. This review covered simulated in-session state. Native WebKit,
assistive technology, persistence across daemon restarts and live delivery
were outside the rendered review. No installed app, household data or
inference calls were used.
