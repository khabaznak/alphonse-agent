# Can I put this away?

**Critic HOLD · 4/10** for closing pending items in the tested Desktop flows
on `7a283b46`. This is a review of specific workflows, not a general score
for Alphonse. The strongest failures block unrelated work.

## What Jo encountered

1. **Conversation can refuse a new message.** One unresolved saved submission
   for “Add pears.” coexisted with a completed follow-up of the same ID and
   an update already included in planning. Jo asked about the next full moon.
   [Desktop](blocked-1280.png) and [compact](blocked-390.png) preserved the
   question, showed a warning and made zero ingress calls. The warning pointed
   to follow-ups. The only useful action was Check submission in Saved message
   drafts. After a simulated submitted result and deletion of that saved draft,
   the [completed row](after-1280.png), planned update, [warning and draft](after-390.png)
   remained. Neither earlier row offered removal. Reconcile exact receipts
   automatically, keep finished work in history and direct real uncertainty to
   its specific check. Verify that an unrelated message can proceed without
   replaying the earlier one.
2. **Scheduled answers can cover both a reminder and Send.** With eight
   answers and a simultaneous book-return reminder, the answer panel intercepted
   a pointer trial on the reminder's Dismiss button even on the
   [healthy path](healthy-1280.png). Eight individual dismissals then let
   Jo close the reminder. When acknowledgement failed, every Dismiss stayed
   disabled. I observed 24 acknowledgement attempts across eight answers.
   Hit testing placed the scheduled panel over the reminder button at
   [1280](overlap-1280.png), [760](overlap-760.png) and [390](overlap-390.png).
   With text entered, it intercepted the center of Send at 1280 and 390 too.
   A single collapsible summary should preserve access to other controls.
   Allow quieting the display during retries. Keep the unconfirmed outcome
   visible on request. Grouping repeated decisions follows
   [Hick’s Law](https://lawsofux.com/hicks-law/).
3. **A reminder list failure removes its own recovery tools.** I simulated
   `owner_reminders_too_many` on list reads at [desktop](cap-1280.png)
   and [compact](cap-390.png). Jo saw reconnect advice while connected.
   Retry repeated the failing read. No row, Cancel or New reminder appeared.
   Return a manageable page of records and explain any limit. In the
   [healthy comparison](timers.png), Mark reviewed reduced six unconfirmed
   items to five after closing and reopening at both widths.
4. **A malformed pending reminder can block new one-time saves.** In an isolated
   browser profile I set the fictional owner's pending reminder key to invalid
   JSON. After a page load at each width Jo entered a valid future date
   and pressed Save reminder. The form closed, [the warning remained](invalid-390.png)
   and no create call occurred. No Stop tracking action appeared. Offer to
   quarantine the unreadable local entry, retain the new draft, and warn that
   an earlier reminder could still exist. This was fault injection. Its
   prevalence among users is unknown.

## Other surfaces

- Work owner questions went from two to one to zero on Desktop. Confirming
  Dismiss question left the other question available through **1 needs you**.
  The prominent single-question action was Reply in Conversation. A visible
  alternative to reply would make dismissal easier to discover.
- [Conversation request status](recovery-1280.png) was collapsed by default.
  Uncertain actions and deliveries had explanations and no dismissal. Failed
  and expired items with permission to abandon showed Stop request. This is
  a wording concern in history. It did not create a second foreground queue.
- Dreaming at both widths supported Dismiss and immediate Undo. Dismissing
  again and returning from Settings left the suggestion hidden and removed
  Undo. Settings → Notifications exposed alert preferences. I saw no inbox
  there. In the separate integration management fixture Manage Gmail reached
  a connected account and Refresh account status. The generic shell fixture
  lacked a matching account session, so its warning cannot establish a
  production defect.

## Method and limits

I ran the unchanged Desktop source in a disposable Vite copy with Playwright CLI
and headless Chrome 159 on macOS at 1280 × 900 and 390 × 844, also checking
the overlap at 760 × 900. I extended a private copy of the commitment review
fixture with in-memory IPC responses as described above. Dreaming and
integration management used their existing fixtures. The coordinator
separately tested daemon behavior. I did not use the installed app, household
records, real delivery, native WebKit, a screen reader, a live model or a
provider. Native notifications, keyboard alternatives to blocked pointer
targets, actual integration failures, approval workflows and timer expiry
remain unverified here. These observations establish what is rendered for
the supplied states and do not measure user incidence.

Usability 0/2 for blocked actions, consistency between conversation and
settings 1/2 for ambiguous alert scope, understanding the goal 1/2 for
leaving completed work in the queue, clarity 1/2 for conflicting submission
states and recovery 1/2 for reachable question and suggestion controls
alongside reminder dead ends.
