# Independent Google read permission review

**Final PASS 9/10 for the rendered owner Settings flow.** On macOS, used Playwright CLI in Chromium at 1280 × 900 and 800 × 800 against Vite on port 1483. The [fixture](../../../desktop/test-fixtures/integration-management.tsx) uses in-memory management replies with the google flag and standing, new or reauth variants. Base c2e4372b with SHA-256 prefixes for OptionalIntegrations f6ad011c4440, AccountServiceDetail d5f10439b363, integrationManagement 6e1eeefc6b7e, styles 9efc1d8fb8c9 and fixture 6140c138ca93.

First pass **HOLD 7/10** with OptionalIntegrations b9665771511c. The [compact form](google-read-critic/first-800.png) ran the next label directly into the calendar ID hint. The [desktop form](google-read-critic/first-1280.png) inserted the authorization action into another line of help text. Applying the [Law of Proximity](https://lawsofux.com/law-of-proximity/), separate each field group and give the action a dedicated row. The revised grid did this at both sizes. All repeated captures had zero horizontal overflow in the main container. Screenshots show full scrollable content.

| Observed journey | Desktop | Compact |
| --- | --- | --- |
| Open a connected Calendar needing routine renewal, then manage its existing dated permission | [Renewal](google-read-critic/1280-auto.png) and [date](google-read-critic/1280-dated.png) | [Renewal](google-read-critic/800-auto.png) and [date](google-read-critic/800-dated.png) |
| Change to Until revoked, authorize, verify the same calendar, then revoke and confirm removal | [Select](google-read-critic/1280-standing.png), [save](google-read-critic/1280-saved.png), [revoke](google-read-critic/1280-revoked.png) | [Select](google-read-critic/800-standing.png), [save](google-read-critic/800-saved.png), [revoke](google-read-critic/800-revoked.png) |
| Create a fresh permission and check the standing default | [Calendar](google-read-critic/1280-created.png) and [Gmail](google-read-critic/1280-gmail-saved.png) | [Calendar](google-read-critic/800-created.png) and [Gmail](google-read-critic/800-gmail-saved.png) |
| Review Gmail renewal and Inbox disclosure | [Renewal](google-read-critic/1280-gmail.png) and [Inbox](google-read-critic/1280-inbox.png) | [Renewal](google-read-critic/800-gmail.png) and [Inbox](google-read-critic/800-inbox.png) |
| Verify explicit Reconnect action when Google requires sign-in | [Calendar](google-read-critic/1280-reauth.png) and [Gmail](google-read-critic/1280-gmail-reauth.png) | [Calendar](google-read-critic/800-reauth.png) and [Gmail](google-read-critic/800-gmail-reauth.png) |

- Usability 2. Both forms now group controls and guidance clearly.
- Consistency 2. Settings distinguishes private Desktop reads from editing. Renewal wording agrees with the [scripted conversation results](google-read-sensei.md).
- Intent 2. New permissions default to standing. Existing dated and standing permissions reopen with their own choices.
- Clarity 1. The saved row identifies the exact calendar and duration. Revocation clears the row but the generic saved notice could explicitly name the removed calendar.
- Recovery 2. Ordinary expiry explains automatic renewal. Reauthorization presents the sign-in action.

No live credentials, network calls to Google, restart persistence, native webview, Skill Discovery screen or live conversation rendering were exercised here. This verdict covers the Settings fixture only.
