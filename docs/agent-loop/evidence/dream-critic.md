# Dreaming · independent Desktop review

**PASS 9/10 for the rendered fixture.** Reviewed Dec 12, 2026 on working tree base `5b7bb917`. Reviewed SHA-256 prefixes were App.tsx `c7e5a17a132a`, Dreaming.tsx `6377f1bd9d15`, dreaming.css `dedabd7ee567`, layoutState.ts `ca7b57855f37` and fixture dreaming.tsx `27ca0ffbad45`. Compared to the [approved mockup](../../design/dreaming.html).

Playwright drove headless Chromium 145.0.7632.6 on macOS at 1280 × 900 and 800 × 800. The [full App fixture](../../../desktop/test-fixtures/dreaming.tsx) ran under Vite at /test-fixtures/dreaming.html with an admin, mocked Tauri IPC, synthetic messages and in-memory settings. No daemon, inference, spend, real schedule, sent request or household data.

The [initial HOLD](dream-critic/dream-critic-initial.png) concerned the switch label wrapping one letter per line at both sizes with CSS `8d94013e64a7`. The complete run was repeated after the fix. Both switch labels stayed on one line and no reviewed Dreaming panel overflowed horizontally.

| Check | 1280 × 900 | 800 × 800 |
| --- | --- | --- |
| Settings from ?disabled, provider disclosure and opt-in | [Off](dream-critic/dream-critic-1280-off.png) · [On](dream-critic/dream-critic-1280-on.png) | [Off](dream-critic/dream-critic-800-off.png) · [On](dream-critic/dream-critic-800-on.png) |
| Third scope with Yearly and keyboard End for 365 days | [Scopes](dream-critic/dream-critic-1280-scopes.png) | [Scopes](dream-critic/dream-critic-800-scopes.png) |
| Overnight summary and confirmed save | [Saved](dream-critic/dream-critic-1280-saved.png) | [Saved](dream-critic/dream-critic-800-saved.png) |
| Conversation, expanded rationale | [Sources](dream-critic/dream-critic-1280-why.png) | [Sources](dream-critic/dream-critic-800-why.png) |
| Dismiss, Undo, draft and edit Friday to Thursday | [Edited](dream-critic/dream-critic-1280-draft.png) | [Edited](dream-critic/dream-critic-800-draft.png) |
| ?revoked refuses draft, composer stays empty | [Refusal](dream-critic/dream-critic-1280-revoked.png) | [Refusal](dream-critic/dream-critic-800-revoked.png) |

- **Usability 2/2.** The compact moon button opens Dreaming. Duplicate scopes and equal times disabled Save with correction guidance. Removing the duplicate and changing the end to 07:00 restored the valid flow.
- **Visual consistency 2/2.** Grouping, slider ticks, green actions and switch match the mockup. The standard composer replaces the prototype editor. The [Law of Common Region](https://lawsofux.com/law-of-common-region/) helps explain why the dated excerpts read as support for this particular offer. Test adding source type alongside each date to distinguish a memory from a direct message.
- **Intent 2/2.** Cadence and lookback changed independently. Turning off both restrictions showed any time and concurrent work. Re-enabling hours showed the overnight range. Reload after an unsaved opt-out restored the saved range.
- **Response quality 2/2.** Both dated excerpts matched the fixture. The offer kept shopping and sending outside the proposed chore. Undo restored the offer. Drafting put the proposed Friday request in the editable composer with an explicit unsent notice.
- **Recovery 1/2.** Refresh was available and clickable after a denied draft. The fixture still lists the suggestion even after refusal, so the same action remains visible. Test a withdrawn item with a real access change before claiming end-to-end recovery.

No assessment of native WebKit, screen readers, other languages, persistent storage, non-admin permissions, cross-user isolation, model quality or actual execution. This verdict covers Desktop presentation and the exercised interactions only.
