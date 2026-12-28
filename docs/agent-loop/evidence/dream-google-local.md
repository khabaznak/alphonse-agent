# Google checks for Dreaming

Candidate based on c5450d45. The four production Python files in the Dreaming change had a combined git diff SHA-256 of `920b78e99ec34ba6cd9debc08a7a1ae353919588ba6d0d6b5c728db7978ef315` during independent testing. [Design and user controls](../../design/dreaming.md).

## Provider review

Suit advised holding live activation pending disclosures, processing isolation and deployment review. The [Google Workspace policy](https://developers.google.com/workspace/workspace-api-user-data-developer-policy) treats derived information as protected. The [Google API Services User Data Policy](https://developers.google.com/terms/api-services-user-data-policy) calls for prominent disclosure and affirmative consent. Personal Mode and standing interactive grants do not authorize Dreaming. [Google MCP approvals](https://developers.google.com/workspace/guides/mcp-elicitation) still apply.

The candidate adds an in-app Limited Use notice and separate approval in Conversation. Only private Desktop context and any separately approved Home Assistant evidence enter hosted planning. Google checks run after inference, and require a matching cited lead. The owner sees counts in memory only. No Google-conditioned draft, follow-up inference or persistent match history is produced. Verify the intended account, applicable notices, operator and household permissions and Codex account terms before live use. The review is advisory. No real-account approval or deployment is part of this exercise.

## Independent Tester

**PASS 9/10** on [14 disposable scenarios](../../../tests/test_dream_google_local.py). Real owner IPC over Unix sockets and disposable SQLite with scripted Codex, synthetic OAuth grants, file session and simulated Google MCP. The paired check made three inference calls before one Gmail search_threads and one Calendar list_events. No model received Google observations. No write, outgoing message or replay after restart. Restart retained the proposal without its counts. Tested no consent, daily and weekly separation, no relevant lead, changed session, revocation during a read, stale drafts, dismissal, timeout and 100-message overload. Initial duplicate tests exposed conflation of simultaneous identical titles. The rerun counted distinct messages and events separately. Recovery lost one point because incomplete checks do not distinguish the cause. Usage figures in fixtures are simulated. No live provider billing or Google account contents were involved.

## Desktop

**Critic PASS 9/10** on Desktop Dreaming.tsx c5090b8a, dreaming.css a01318f0 and fixture cbd2b8f0. The full Desktop App used simulated IPC in Chromium via [the Dreaming fixture](../../../desktop/test-fixtures/dreaming.tsx).

| Viewport | Independent selections | Mixed approval | Private results |
| --- | --- | --- | --- |
| 1280 × 860 | [Settings](dream-google-local/1280-settings.png) | [Consent](dream-google-local/1280-mixed.png) | [Suggestion](dream-google-local/1280-offer.png) |
| 800 × 700 | [Settings](dream-google-local/800-settings.png) | [Consent](dream-google-local/800-mixed.png) | [Suggestion](dream-google-local/800-offer.png) |

Daily Gmail and weekly Calendar stayed independent. Mixed scopes required both confirmations. Keyboard approval, decline, offline reasons, stale replacement or removal, revoked approval, refresh and editable unsent drafts worked. The generic error does not name the changed service. The consent screen identifies the source without the account address. The illustrative fixture differs in coverage and Outlook wording. Native Tauri, screen readers and multilingual fidelity were outside this check. All 16 Dreaming UI tests passed. TypeScript passed in isolation on the base plus the UI changes. The shared checkout also had unrelated WorkDashboard type errors during review.

## Harness

Flo passed the scripted privacy boundary. Google planning calls have no Google result feedback. A future simplification could nominate checks in the final study instead. Following review, empty incomplete checks say unavailable rather than showing zero. The restart rehearsal now sets the same simulated date before both daemon startups to prevent the real startup tick from expiring the fictional offer too early.

## Final behavioral gate

**Sensei PASS** on the final production diff `01857e30dd390e89cc26241ed5eba37d3524ece5d0c7a760c17fbec376a42833`. Independent owner IPC rehearsal with disposable databases, scripted inference and fake Google MCP produced 25 passes, two live-model skips and three additional passing probes. The mixed probe used three scripted calls and 45 fixture tokens.

- **Consent and scope isolation passed.** Declined, pending, stale or changed authority prevented checks. Daily Calendar and weekly Gmail remained separate.
- **Relevant private suggestions passed.** An owner checklist received counts after study. Unrelated, missing and duplicate suggestions did not prompt a Google read.
- **Coverage and recovery passed.** A Gmail timeout displayed unavailable alongside one Calendar match. A successful empty check showed zero. Simultaneous distinct records counted separately.
- **Cancellation, dismissal and restart passed.** Disabling during Gmail prevented Calendar and publication. Revocation withdrew the draft. Dismissal and restart cleared counts without replay.

Ownership, insight, resilience, accountability, resourcefulness and proactiveness each scored 2/2. Creativity and independent model judgment remain untested. The combined Python Dreaming suite passed 104 tests with six skips. No live Dreaming sources were activated.
