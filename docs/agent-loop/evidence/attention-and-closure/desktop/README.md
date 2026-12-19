# Critic review of #446

**Final Desktop PASS, 9/10.** The original warning had a way out of the
dialog but no way to finish the review. On this candidate the owner can
put the warning away, verify that the list is quiet and recover the decision
later. Delivery stays unconfirmed. This judgment concerns the rendered
Desktop flow.

Reviewed December 18, 2026 in Mexico City, base `1c8b8043`, with uncommitted
Desktop changes. The final reviewed files produced
`9b0d660368c0c40c6b2bf871b422ab43fdf4d0a5d0d0e62ebef0986af36d6d15` with

```sh
shasum -a 256 desktop/src/{App,CommitmentReview,WorkDashboard,OwnerRecoveryPanel,NewReminderFromReview}.tsx desktop/src/{commitment-review,new-reminder-from-review}.css desktop/test-fixtures/commitment-review.tsx desktop/src/ownerReminderTime.ts | shasum -a 256
```

Playwright CLI drove a disposable headless Chrome 159 profile against the
[Desktop fixture](../../../../../desktop/test-fixtures/commitment-review.tsx)
on loopback Vite at 1280 × 900 and 390 × 844. Both widths exercised light
and dark appearances. The fixture mocks Tauri IPC in memory. Reloading it
resets the household. No installed app, real provider, household records,
paid calls or model tokens were used for this UI review.

## What Jo could do

- In `?case=warnings` the [first detail](390-detail.png) put the channel,
  local date and uncertainty before the decision. Tab reached **Dismiss
  warning**. The [long title](390-long.png) wrapped. Back returned focus
  to the original row. Escape left the warning active. With
  `?case=interrupted`, expanding [Details](390-interrupted.png) distinguished
  a worker claim from a send.
- Jo dismissed one of two warnings, used [Undo](1280-undo.png), then dismissed
  both. Work and the review list agreed at 2, 1, 2, 1 and 0. The desktop
  sidebar flag disappeared. Both records stayed [in history](390-cleared.png).
  Jo closed and reopened [Work review](390-quiet.png), then
  [restored one](390-restore.png). The desktop sidebar showed one warning.
  Switching to [Max's shared work](390-member.png) hid the review entry.
  Returning to Jo showed one warning. At compact width the Work shell hides
  the sidebar, so I checked the banner and dialog counts there.
- A separate [draft](390-draft.png) for the pantry reminder rejected an
  empty time. Jo cancelled, reopened, edited the message, supplied a new
  time and [reviewed](390-preview.png) a single private Desktop alert.
  Tab reached Cancel first. The explicit Create action returned a receipt.
  The two other warnings stayed active.
- **Initial HOLD.** Reopening [the saved receipt](1280-initial-reopened.png)
  showed a perpetual checking message alongside success. Back remained
  disabled. After correction I completed the same flow at both widths,
  verified the saved time and text on [reopen](1280-reopened.png), and
  used Back successfully. [Compact receipt](390-reopened.png).
- `?case=conflict` retained [both warnings](390-conflict.png). The
  [revoked view](390-revoked.png) in `?case=revoked` withheld the content
  and offered Refresh review. Neither claimed success.
- With `?case=offline-route`, [Check integrations](390-offline-route.png)
  opened Settings. [Manage Telegram](390-manage.png) was available for the
  signed-out channel below the personal accounts. The fixture lacks an
  active personal account session. I did not connect an account.
- For #451 a browser-only fixture override supplied two synthetic conversation
  requests with recoveries marked failed and continuation expired, both
  with `can_abandon` true. After the copy correction the
  [request statuses](1280-recovery.png) preserved the failed outcome and
  [earlier activity](390-recovery-scrolled.png) without implying the user
  had failed to reply. With one answered question and one waiting question,
  only the [current approval](390-approval.png) counted in Work.

## Final recheck

The earlier PASS scored 9/10. The digest before the two follow-up changes
was `d0792dd02497ec5939c4d93b554ef673bf7887c193c31db4d23eb15f6bf86c1b`
using the command above without the last file. Recovery lost one point
because Jo had to search for Telegram among unrelated accounts.

After the focus correction, pressing Enter on Check integrations put
keyboard focus on Manage Telegram at [desktop](1280-focused.png) and
[compact](390-focused.png) widths without a manual scroll. The button was
enabled, fully visible and unobscured at its center in both layouts.

I also rechecked the revised date handling at both widths, with the
browser timezone set to America/New_York. Blank and past dates, the
[skipped minute](1280-gap.png) on March 14, 2027 at 02:30 and the
[repeated minute](390-repeat.png) on November 7 at 01:30 all kept the
draft editable and withheld Create. I cancelled, supplied a new draft,
previewed January 11 at 09:15 EST and explicitly saved it. The
[reopened receipt](390-eastern-reopened.png) preserved the new text and
date. Back worked and the two unrelated warnings remained.

## Final scores and limits

Usability 2/2, consistency across Settings and conversation 2/2, intent 2/2,
clarity 1/2 and recovery guidance 2/2. The
[conversation evidence](../conversations.json) agrees that dismissal leaves
the underlying outcome unknown. The [cognitive load](https://lawsofux.com/cognitive-load/)
heuristic suggests a small copy improvement. Blank, skipped and repeated
times currently share “Choose a valid local time that occurs exactly once.”
Test whether people can correct a draft faster if the form distinguishes
a missing date from a clock change and suggests choosing a different time.

I checked the review controls with keyboard and pointer. No horizontal
overflow appeared in the dialog, actions, rows or banner checks. Native
WebKit, assistive technology, actual delivery, provider repair, durable
storage and cross-process restart are outside this mock UI review.
