# Independent review of the Google ownership disclosure

**Critic PASS · 9/10** on 28 December 2026, base `9c51ea26`. Final reviewed SHA-1 prefixes for Desktop source were `486be36b` (Dreaming.tsx), `62665ba0` (OptionalIntegrations.tsx), `f18ed7be` (GooglePrivacy.tsx) and `9cb3c8f0` (googlePrivacy.css). The first candidate named Codex in the planning disclosure even with the fixture's Example model. I reran both widths after the wording changed to the configured provider.

I compared against the requested visible ownership summary, expandable detail, explicit grant and scope controls, and unavailable cloud analysis and lasting memory states. No separate pixel mockup was supplied. I used Vite on loopback port 5289 with isolated Chromium, simulated IPC and synthetic records at 1280 × 860 and 800 × 700. The service fixture was `/test-fixtures/integration-management.html?google&standing`. The full Desktop fixture was `/test-fixtures/dreaming.html` with `?google`, `?consent&google`, `?consent&semantic`, `?consent&semantic&mixed` and `?consent&semantic&revoked`. Local screenshots and Playwright CLI runs are under `/private/tmp/ownership-critic/`, including `check.js`, `count.js`, `result.log`, `counts.log` and width-prefixed captures.

| Dimension | Score | Observations at both widths |
| --- | --- | --- |
| Usability | 2/2 | The collapsed summary was visible on both service pages. Enter toggled the details with visible focus. Content wrapped without horizontal overflow. I saved and revoked Inbox and calendar read permissions and saw the corresponding fixture calls. |
| Settings and Conversation | 2/2 | I added Gmail to weekly Calendar, marked weekly analysis via Space and saved. Daily remained separate. Approval required both checks. Counts alone omitted analysis. Mixed reviews also required the separate Home Assistant check. |
| Understanding | 2/2 | Details distinguish local history, Gmail excerpts sent for interactive summaries, and local processing of scheduled Google results. Cloud analysis for Google Dreaming and saving lasting insights were visibly unavailable, disabled and unchecked. |
| Clarity of responses | 2/2 | The card identified the weekly scope and on-device processing. Approval produced an inspectable, dismissible suggestion. Decline confirmed clearing optional sources. |
| Recovery | 1/2 | Revoked consent produced an error and Refresh cleared both selections. The affected service was unclear. The fixture rejects label loading. I saw retry guidance and cancelled without granting label access. |

The [Law of Common Region](https://lawsofux.com/law-of-common-region/) supports placing the affected scope next to its permission. On compact screens the weekly summary scrolls out of view at approval. Test repeating the schedule by the analysis checkbox and naming the affected source on failed approval.

This review covers the rendered owner experience. It does not verify live grants, provider behavior, legal compliance, local storage guarantees, successful Gmail label loading, screen reader behavior, the native shell or real model responses.

## Final review after removal of Apple analysis

**Critic PASS · 9/10.** This verdict supersedes the analysis controls described above. On the same base, the final SHA-1 prefixes were `acd020f2` (Dreaming.tsx), `a01318f0` (dreaming.css), `f5278072` (dreaming fixture). The ownership disclosure and integration sources remained identical. I repeated both sizes and the account interactions, using `?migrated`, `?google`, `?consent&google`, `?consent&google&mixed` and `?consent&google&revoked`. Screenshots and run logs are in the same scratch directory under `final/`. The first migration check searched for earlier wording and timed out. I inspected the rendered pause notice and reran using its current text.

- **Usability 2/2.** The ownership details remained keyboard operable. The disabled cloud and lasting memory controls remained unchecked. Gmail and Calendar grants could still be saved and revoked. Neither width showed overflow.
- **Settings and Conversation 2/2.** Google sources remained independent by schedule. I found no Apple analysis option or analysis approval. Google read permission alone enabled Google-only approval. Mixed reviews also required household permission.
- **Understanding 2/2.** Both views explained local match counts and coverage. The pause notice explained that scopes without integrations can include private Telegram messages. Saving the unchanged cleared schedule dismissed the pause notice and showed no Google approval. Reselecting Gmail and Calendar and saving required fresh approval.
- **Response clarity 2/2.** In the migrated case I inspected a suggestion citing two matching Inbox subjects with partial coverage and one matching past event title with complete coverage. The reason referred to the conversation. Dismiss removed the card.
- **Recovery 1/2.** Decline cleared optional sources. Refresh cleared the previous choice on failed approval. The generic error still lacked the affected source. Test naming the service beside Refresh.

The same limitations apply. Migration was simulated and this review cannot establish actual daemon-side removal, pause enforcement or data transfers.
