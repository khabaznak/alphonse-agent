# Independent Desktop review of Dreaming source access

**PASS 9/10** for the rendered interface. Working tree based on `427fbc8f858a`. SHA-256 prefixes are `48819119633c` for Dreaming.tsx, `1c24463343b3` for dreaming.css, `c1faf9f1d0b4` for App.tsx and `2fbc1dbc0e31` for [the full App fixture](../../../desktop/test-fixtures/dreaming.tsx). The [approved design](../../design/dreaming.html) establishes the existing settings, schedule and suggestion patterns. Per-scope integration selection and consent extend it.

Headless Chrome 159.0.8154.113 on macOS via Playwright, local Vite fixture /test-fixtures/dreaming.html. Admin and connected services were simulated via Tauri mocks. The earlier server had stopped, so I started a fresh instance. My first navigation script expected Conversation inside Settings. I followed the rendered Back to Alphonse button and repeated the full flow.

| Rendered state | 1280 × 900 | 800 × 800 |
|---|---|---|
| Selected sources from ?disabled | [Sources](dream-integrations-critic/1280-sources.png) | [Sources](dream-integrations-critic/800-sources.png) |
| Three scopes saved | [Saved](dream-integrations-critic/1280-saved.png) | [Saved](dream-integrations-critic/800-saved.png) |
| All sources in ?consent | [Disclosure](dream-integrations-critic/1280-top.png) | [Disclosure](dream-integrations-critic/800-top.png) |
| Confirmation required | [Approval](dream-integrations-critic/1280-approve.png) | [Approval](dream-integrations-critic/800-approve.png) |
| Expanded suggestion | [Evidence](dream-integrations-critic/1280-citation.png) | [Evidence](dream-integrations-critic/800-citation.png) |
| ?changed and ?offline | [Stale](dream-integrations-critic/1280-changed.png) · [Offline](dream-integrations-critic/1280-offline.png) | [Stale](dream-integrations-critic/800-changed.png) · [Offline](dream-integrations-critic/800-offline.png) |
| ?consent&revoked | [Refusal](dream-integrations-critic/1280-refused.png) | [Refusal](dream-integrations-critic/800-refused.png) |

- **Usability 2/2.** Turning on Dreaming exposed separate optional choices. The four choices wrapped into two columns at compact width. No horizontal overflow appeared in the Dreaming panel. The compact disclosure required vertical scrolling and its controls remained reachable.
- **Settings and Conversation consistency 2/2.** Selected Home Assistant daily, Calendar weekly, then added Outlook monthly. Cross-checked the two other boxes were clear. After save, approval and return to Settings all three selections persisted. Declining in a separate run cleared the weekly Calendar choice.
- **Intent 2/2.** Saved status directed the owner to Conversation for approval. The offer of read-only help described the decision to consult selected sources and distinguished current values from historical titles. Approval stayed disabled until the training checkbox was checked.
- **Response quality 2/2.** The fictional grocery suggestion identified separate dated conversation and Google Calendar evidence, proposed a draft and left the decision to the owner. Refusal gave no false success and no draft appeared.
- **Recovery 1/2.** A replaced Gmail connection and unavailable Outlook connection blocked saving. Selecting Gmail again and removing stale Outlook restored Save. Offline sources were disabled. After refusal Refresh returned to the pending review. The compact flow can put the schedule above the visible approval controls. Applying the [Law of Common Region](https://lawsofux.com/law-of-common-region/) as a heuristic, test a concise summary beside the buttons so the owner can recheck which schedules they are approving.

Scope excludes actual device lookup/control or MCP setup, accounts, model behavior, provider terms, revocation and data deletion in the daemon, non-admin users, macOS WebKit, and assistive technology. The stated 24-hour retention needs separate verification across sleep or shutdown. No model call, live read, send, or household change occurred in this fixture.
