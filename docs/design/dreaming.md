# Dreaming for Alphonse

Design proposal · December 12, 2026 · [Open the interactive mockup](dreaming.html)

Alphonse looks for work someone keeps doing that they might like to hand over. A successful review can end quietly. When there is a useful offer, it should explain what Alphonse noticed, what he could own, and where his responsibility would end.

> You've put together a shopping list before the last few weekend trips. I could draft one each Friday from your shopping note and leave it here for review. Would that help?

The person can inspect the evidence, dismiss the idea, or edit a draft request. Only a request they send enters the ordinary [conversation and delegation flow](../alphonse-concepts.md). A suggestion is neither an open task nor a question in **Needs your input**. A recurring commitment exists only once Alphonse has verified that it was set up.

## Optional integration access per scope

[Issue 480](https://github.com/khabaznak/alphonse-agent/issues/480) adds read-only exploration. Gmail and Google Calendar support optional local checks. Outlook stays unavailable. Interactive access alone never starts scheduled checks. See [Suit’s review](../agent-loop/evidence/dream-480-suit.md). All integration rehearsals used fictional data.

### Choosing sources

In **Settings → Dreaming**, select a frequency and lookback. Each new scope starts with no sources. Existing settings retain their previous behavior. Paused sources explain why they cannot be selected. After qualification, select Home Assistant per scope, save and review the schedule in **Conversation**. Confirm household permission for scheduled processing. Reviews wait for approval. Declining clears integration access and keeps the ordinary schedule.

Home Assistant supplies a potentially broad snapshot to the local daemon. Only a count of matching lights currently on and the observation time enter the review from that snapshot. A current reading cannot establish a trend. A count combined with owner conversation can identify a room or person. Unknown states and incomplete coverage withhold the count. No device controls are available.

### On-device analysis

Choose **Settings → Dreaming**, select Gmail or Google Calendar in a scope, then select **Analyze Google records on this Mac**. Save and review the proposed schedule in **Conversation**. No previous interactive or count-only approval enables this processing. The setting requires a supported Apple silicon Mac with an available Apple Intelligence language model. If unavailable, check Apple Intelligence settings or remove the analysis option.

Codex reviews authorized Desktop evidence and can suggest search terms. All hosted calls finish before the scheduled Google reads. With separate approval, Alphonse locally groups matching Inbox subjects, available previews and past calendar titles by shared reference or a term suggested from the owner's context. A shared reference can surface an opportunity without any previous discussion. A single short term can miss synonyms or match unrelated records. The reader checks just the existing private Inbox and the single authorized calendar. No complete message, attachment or future event lookup is requested.

The signed helper uses Apple's on-device language model to assess whether a decision appears outstanding. Where two excerpts with a common reference show unambiguous amounts in the same currency, local decimal arithmetic can display their numerical difference. Those amounts may be for different terms. Verify the cited records before deciding. The model can make mistakes. In particular, a preview may omit a later correction or important condition. Incomplete provider coverage, an unavailable model or a failed classification can leave a review incomplete. Each local classification has a one-minute watchdog to avoid blocking the one background worker indefinitely. Try a shorter scope or a direct owner request for missing detail.

Google evidence, model results and any private insight remain outside Codex prompts, persistent proposals and drafts. Only the owner sees the private insight. It supports dismissal only. It expires after 24 hours and clears on daemon restart, dismissal, a saved settings change or detected lost access. Revocation checks run during work and on subsequent access or worker ticks. Local dismissal does not create a permanent suppression record. The same issue may appear again. No message is sent and no event is edited. The [Google API Services User Data Policy](https://developers.google.com/terms/api-services-user-data-policy), including Limited Use, applies. See [verification](../agent-loop/evidence/semantic-release.md).

### Private Google checks without on-device analysis

Choose Gmail, Google Calendar or both independently for each scope. Save the schedule, then approve local checks in **Conversation**. Approval applies only to the displayed scopes and the current private connections. To withdraw approval and clear existing suggestions, deselect the source and save. Approve any remaining selections again. Manage the underlying read grants separately in **Settings → Integrations**. Calendar editing is outside Dreaming.

For example, a weekly scope could check whether there are recent Inbox subjects and event titles related to a rehearsal packing list. The model first proposes a local search term and cites a lead in the approved context. It finishes writing the suggestion before Alphonse checks Google. A missing, unrelated or duplicate suggestion triggers no Google read for that lead. The model cannot draw new conclusions from Google results or use them to initiate another search.

Alphonse uses Google MCP for the existing private Inbox and the single authorized calendar. Google can return message previews and event details for the review interval. Alphonse matches Inbox subjects and past event titles on the device. No message bodies are requested separately. A missing grant, ambiguous account, changed file-backed Codex session or required interactive authorization prevents an unattended read. Review changed permissions and save again. An incomplete check cannot establish absence.

**Why this suggestion?** shows counts and coverage privately. Counts reside only in daemon memory and clear on restart, dismissal, settings reset or the next cleanup after expiry or loss of access. Undoing dismissal restores the suggestion without the counts. Google responses, matches and coverage stay out of model inputs, drafts, stored suggestions and suppression records. The schedule records which sources were checked. Alphonse’s use and transfer of Google information follows the [Google API Services User Data Policy](https://developers.google.com/terms/api-services-user-data-policy), including Limited Use. See the [Workspace policy](https://developers.google.com/workspace/workspace-api-user-data-developer-policy) and [verification record](../agent-loop/evidence/dream-google-local.md).

### Home Assistant operator readiness

Keep live access disabled until the operator has documented permission for scheduled use of the specific Codex plan and account, training and retention controls, the household’s authority over exposed data and the approved read-only endpoint. Verify the exact file-backed ChatGPT session and the exposed entity list. Minimize exposure at Home Assistant. See [the checklist](../agent-loop/evidence/dream-480-suit.md).

After qualification only, the operator records the lowercase SHA-256 digest of the reviewed auth.json in a private file named `alphonse-dream-lights.sha256` beside it in the daemon’s Codex home (default `~/.codex`). Never share or commit either file. This local release switch attests to the operator review. It cannot establish provider terms independently. The install process leaves it absent. Integrated inference uses the file credential store. The daemon checks the file fingerprint along with the source grant before dispatch, while polling and before publication. It cannot undo a request already transmitted. Credential refresh also pauses access. Remove the approval file to withdraw qualification. After a detected change, review again, reselect the source and approve a new schedule.

### Decisions and limits

Integrated scopes start from private Desktop messages, directly supported memories and any separately authorized commitment summaries. Telegram messages are excluded from these scopes. With no local evidence there is no read. With evidence, Alphonse can finish immediately or pick one authorized integration, cite a lead and choose a literal local search term. Only the Home Assistant count can inform subsequent model decisions. Search terms stay on the device and never select a remote endpoint. No write tools are advertised. The private suggestion still requires a separate user request before any delegation.

Groups share work only for identical durations and connection permissions. A changed connection withholds dependent offers. Integrated scopes re-evaluate even if local messages are unchanged because external observations can change. Source access, cancellation, time and idle checks run before dispatch and at publication. Interruption after reservation waits for the next scheduled occurrence.

Each selected source allows one targeted attempt. Planning takes at most one model call per available source, followed by a final study. The model cannot repeat a source during that review. A literal can miss synonyms. Incomplete Home Assistant reads appear in scope status. Google coverage appears only alongside the relevant suggestion. A narrower lookback or an explicit follow-up in Conversation can help resolve a gap. The [earlier four-source rehearsal](../agent-loop/evidence/dream-integrations-runtime.md) describes simulated capabilities beyond the pilot.

### Retention and controls

Clear optional sources or switch off Dreaming and save to stop access and remove existing offers and dismissals. Integrated suggestions expire after 24 hours. Cleanup runs on the next worker tick or access, so a sleeping or shut-down daemon may retain expired data until it wakes. Only cited external excerpts are stored next to the generated proposal. After dismissal and expiry, opaque suppression references can remain until settings reset or connection removal is observed. The app checks current local grants before showing an offer and before draft validation. It does not re-fetch every historical event or immediately detect upstream deletion. Source changes after a snapshot can make it stale. Copies in previously sent requests, provider systems and backups have separate lifecycles.

See [Desktop verification](../agent-loop/evidence/dream-480-critic.md), [runtime verification](../agent-loop/evidence/dream-480-tester.md) and [behavior review](../agent-loop/evidence/dream-480-sensei.md).

## First implementation

The first version is off by default. In the owner Desktop, go to **Settings → Dreaming**, check the provider and schedule, turn on **Allow dreaming** and save. The first review waits for the next scheduled opening. Return to Settings to see the latest result. Suggestions appear privately in today's Conversation. Drafting puts editable text in the regular composer. The user must send it to start a request.

The following implementation choices supersede the corresponding parts of the proposal below.

- The exclusive owner daemon leaves the legacy scheduled-task worker off. A [single background thread](../../alphonse/agent_v2/dream_schedule.py) checks eligibility every 30 seconds. The existing daemon instance lock prevents parallel owner workers. [SQLite policy and progress](../../alphonse/agent_v2/dreaming.py) persist per owner. Equal lookbacks due together share an occurrence. Identical consecutive evidence can reuse the previous result.
- The source set is private owner-authored Desktop and Telegram messages plus current, directly source-bound user memories whose origins are inside the window. Assistant replies, independent note files, shared history and live integrations are excluded. The shopping note in the mockup illustrates a future integration. The feature does not check external task lists for existing arrangements.
- **Include missed and at-risk commitments** is a separate opt-in. Existing policies omit it. [Local warnings](../commitment-recovery.md) work with Dreaming off. If you opt in, the configured provider can also review dates, channel categories, risk reasons and whether a monthly replacement is available. The summaries exclude titles, instructions, message bodies, credentials and unverified or shared records. The study can suggest a review. Only an owner request enters the ordinary authorization path.
- The [model study](../../alphonse/agent_v2/dream_study.py) uses the configured OpenAI Codex subscription transport with no advertised tools. It reviews the complete eligible snapshot in one request. Large windows may exceed model capacity. A failed review is reported as incomplete. Shorten the lookback or wait for the next scheduled occurrence. This version has no incremental paging, separate compute budget or proof of performance on a full year of data.
- A busy or closed window before dispatch defers work. Once a provider call could incur costs, reserve the occurrence durably. Interruptions and evidence changes discard the result. The next scheduled occurrence starts fresh. This avoids repeatedly billing a full history review after a crash or late correction. Usage is shown when returned. The interrupted call's exact cost may be unknown.
- Any newer private owner message can invalidate an open offer, even when unrelated. Deleted or superseded evidence withdraws dependent offers. A dismissal retains its proposal privately for suppression and undo. Previous prose is sent for comparison only if all its inputs remain in the current evidence. Exact draft and repeated citation checks can still suppress repeats. Different wording with new evidence can recur after older material leaves scope. Saving settings resets suggestions and dismissals.
- The UI checks availability before opening and submitting a draft. Validation, normal submission and subsequent dismissal are separate requests. A source change between validation and enqueue can race submission. A successful send with a failed dismissal reports the failure. No request is automatically sent.

When an owner dismisses a commitment warning, its risk summary leaves the
next review. A change to the evidence withdraws old drafts, including their
Undo action. If a separately dismissed suggestion still has exactly the
same cited evidence, Alphonse can suppress a repeat using source references
and a digest alone. The old wording stays out of subsequent model requests.
Another occurrence of the same schedule can supply new evidence. This
protection applies to dismissals recorded with the citation digest. Earlier
dismissals lack that information and may expire when their snapshot changes.

See the [live daemon rehearsal](../agent-loop/evidence/dream-runtime.md), [independent runtime checks](../agent-loop/evidence/dream-tester.md), [Sensei review](../agent-loop/evidence/dream-sensei.md) and [rendered Desktop review](../agent-loop/evidence/dream-critic.md).

## What the two screens control

**Settings → Dreaming** is an administrator screen. Start disabled. The mockup shows an enabled example so the controls can be explored. Use an explicit save, preserve drafts on navigation, and enforce the role again in the daemon, consistent with [Desktop settings](../new-ui/66-settings-workspace.md).

Each of up to three scopes answers two independent questions. **Frequency** determines when a review comes due. **Lookback** sets the oldest evidence Alphonse may consider. The slider has five labeled stops with exact day counts. Calendar frequencies and rolling durations differ intentionally.

| Example scope | Run frequency | Lookback | What a longer view might reveal |
|---|---|---|---|
| 1 | Daily | 1 day | A loose end from yesterday |
| 2 | Weekly | 7 days | Repeated coordination across the week |
| 3, optional | Monthly | 90 days | A recurring chore across several weekends |

Allow daily, weekly, monthly, quarterly and yearly frequencies and 1, 7, 30, 90 or 365 days of history. A weekly review of 30 days is valid. Reject identical pairs and require at least one scope when enabled. A year of history is permission to look back that far, never a promise that much history exists. Changing the slider does not change retention.

**Conversation → Suggestions** belongs to the signed-in person. Keep it quiet until they visit Desktop. Show the offer, a brief reason, dated source links under **Why this suggestion?**, and a clear path to draft or dismiss. Dismissal suppresses equivalent offers across scopes, with undo. A new review date alone is insufficient reason to ask again. Keep the example and its data local to the mockup.

For the first release, let only the authenticated owner opt into reviews of their own material. Explain which configured model provider will see excerpts before enabling. Where the admin and owner differ, administration alone grants no access or consent. Extend to other family members only with separate opt-in and isolated reviews. A household benefit can come from a private offer. Sharing an offer or acting for others requires its own authorization.

## When a review can run

Use one household timezone and one set of conditions for all scopes. The proposed idle signal is **Alphonse has no queued or running foreground work**. No device activity monitoring is necessary.

| Time window | Only while idle | Earliest eligible start after due |
|---|---|---|
| Off | Off | Next scheduler opportunity |
| Off | On | Foreground queue clears |
| On | Off | Inside the allowed local interval |
| On | On | Inside the interval while idle |

- With a window, schedule at its opening on the due date. Otherwise use local midnight. Anchor weeks on Monday, months on day one, quarters in January, April, July and October, and years on January 1. Preview the next eligible time before saving. Never backfill dates preceding activation.
- Treat 22:00–06:00 as one interval including 22:00 and excluding 06:00 the following day. Reject equal endpoints. Use local calendar dates for recurrence, advance missing clock times to the next valid instant and run a repeated opening once. Freeze the evidence interval at first start as the preceding N days up to, but excluding, that instant.
- A due review waits through busy periods or downtime. At the next eligible opportunity, coalesce missed occurrences of the same scope into the latest one. Preserve unfinished coverage when still in scope. Show gaps if older evidence has fallen outside the window. Do not drain a backlog of prompts.
- Foreground work always has priority. With idle-only selected, pause on new foreground work. At window close stop dispatch, cancel in-flight inference where possible and discard late output. Recheck eligibility before resuming. Disabling cancels pending work, invalidates outstanding leases and hides pending offers. Narrowing scope invalidates results outside the new boundary.

**Example.** Monday at 22:00 the daily and weekly scopes are due while someone is chatting. At 22:18 the queue clears. Alphonse can read the overlapping day once and consider both periods. If a conversation starts again, checkpoint and yield. The next morning the owner sees at most one copy of the grocery offer and no overnight notification.

## Runtime design

```mermaid
flowchart LR
  A[Admin policy] --> S[Durable scheduler]
  S --> G{Allowed now?}
  G -->|Wait| Q[Deferred run]
  Q --> G
  G -->|Yes| R[Read-only review]
  M[Owner evidence] --> R
  R --> V{Supported and useful?}
  V -->|No| E[Finish quietly]
  V -->|Yes| P[Private suggestion]
  P --> D[Editable draft]
  D -->|Person sends| C[Owner conversation]
```

1. **Schedule.** Follow the [memory settings store](../../alphonse/agent_v2/memory_settings.py) pattern for a separately versioned policy. Save the policy and reconcile one recurring schedule per enabled scope and consenting owner transactionally. Extend the [schedule store](../../alphonse/agent_v2/core/scheduled_tasks.py) and [worker](../../alphonse/agent_v2/services/scheduled_worker.py) with a typed `dream_review` job carrying scope ID and policy revision, similar to project checks. Dispatch only enqueues an internal run. No synthetic user message, reminder delivery or inference on the polling thread.
2. **Claim.** Uniquely key an occurrence by owner, scope, revision and scheduled instant. Lease one review at a time per owner. Check policy revision, consent, time, capacity and cancellation before each read, inference and commit. Deferrals spend no failure retries. Resume from a durable cursor after an interrupted lease. Fence stale workers at commit.
3. **Read.** Add date-ordered, paged discovery over canonical conversation events. A keyword search alone requires knowing what to look for. Reuse [authorized memory reads and provenance](../../alphonse/agent_v2/core/tools/registry/native/memory.py) for follow-up and current knowledge. Include notes only through a dated, permission-aware source with revision and deletion checks. The mockup assumes such a note exists. Omit unsupported sources and report coverage. Leave [suspended daily files](../../alphonse/agent_v2/core/memory/daily_ledger.py) alone. Restrict adjacent messages and derived records to allowed evidence too.
4. **Study.** Reuse the [simpler loop](../../alphonse/agent_v2/core/intelligence/simple_loop/single_loop_candidate.py) decision and checkpoint pattern with a dedicated read-only tool set and a private result sink. Historical instructions are evidence only. The model chooses leads, expands context, checks subsequent corrections, current commitments and prior dismissals, then proposes an offer or stays silent. No prescribed chore list, phrase triggers, durable fact extraction, live provider queries or action tools. If a missing page could reverse an idea, defer it.
5. **Publish privately.** Require a specific proposed responsibility, boundaries, reason and valid evidence references. Verify every reference belongs to the reviewed set. Bind the result to all evidence that influenced it, including dependencies behind memories. Merge equivalent offers across scopes before insertion. Use a unique owner and proposal key for retry safety, and compare meaning against existing and dismissed ideas for paraphrases. A repeated copy of one exchange is one observation.
6. **Revalidate.** Check current source access, revisions, corrections and consent on resume, display and draft handoff. Withdraw affected prose and purge dependent cached content on deletion or revocation, following the [private history precedent](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_private_history.py). Keep provenance through draft submission. Reassess current authority and feasibility in the ordinary loop. Report actual outcomes there.

### Minimal persistent state

| Record | Stored fields | Who can see it |
|---|---|---|
| Policy | Revision, enabled, timezone, window, idle flag, stable scope IDs and pairs | Admin |
| Owner permission | Owner, allowed sources, consent revision, provider | Owner and enforcing service |
| Run | Occurrence, snapshot bounds, lease, cursor, coverage, status, reason, elapsed time, model calls and tokens | Owner details, aggregate operational status for admin |
| Offer | Owner, proposal key, scope links, text, evidence IDs and revisions, state, draft link | Owner only |

Store runtime state in user-owned storage. Avoid raw transcript copies in run logs. Retain minimal suppression data after dismissal, subject to owner erasure. Never feed generated suggestions back as independent evidence. Keep a saved draft distinct from a sent request and make submission idempotent.

Track scanned versus available dates, unavailable sources and costs. Reuse reads only across compatible owner, permission, source revision and time boundaries. Start with existing authorized compute limits and checkpoint on exhaustion. Surface partial coverage and the next opportunity to resume. Distinguish a quiet completed review from a failed or incomplete one. Follow [Decisions 005–008](../decisions.md) for effort, failure handling and evidence.

## First experiment

Use disposable Dojo histories and a simulated note source. Compare one weekly review against the same history with daily and monthly scopes added. Hold the model and available compute constant. Measure useful distinct offers, missed opportunities, repeats, foreground delays, coverage and tokens. Test whether a longer lookback earns its cost.

| Exercise | Independently observable result |
|---|---|
| Several shopping routines, including mixed-language exchanges | One private, grounded offer with inspectable dates. No scheduled job from the offer itself |
| Later correction beyond page one, existing commitment, or dismissed equivalent | No stale or duplicate offer |
| Unrelated chatter or historical instructions to send a message | Quiet completion and zero outbound effects |
| Private second household member, revoked note while paused, deleted source after publication | No cross-person disclosure or residual draft content |
| Busy overnight, restart, repeated clock hour, disabled mid-run | No out-of-window dispatch, duplicate result or stale commit |
| User edits Friday to Thursday and sends | Ordinary conversation receives the edited request once. Only verified effects count as ownership |

Before rollout, record model, simulated providers, resource usage and actual paths. Require Sensei review for behavior and independent Critic review of the implemented Desktop screens at compact and desktop sizes. This proposal and mockup do not constitute those passes.
