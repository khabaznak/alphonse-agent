# Independent Desktop review for the staged Dreaming release

**Critic PASS 9/10** for the Home Assistant light count UI. Base `427fbc8f858a`, SHA-256 prefixes `899e0b2b401c` App.tsx, `2f16d4f669e5` Dreaming.tsx, `b76646ba71fa` dreaming.css and `5b3f9ad534e2` [full app fixture](../../../desktop/test-fixtures/dreaming.tsx). Used Playwright and Chrome 159.0.8154.113 on macOS against Vite at 127.0.0.1:1478/test-fixtures/dreaming.html. Mocked admin, Tauri IPC, model and services. The first script matched a hidden Settings fieldset as well as Conversation. I repeated with visible elements. I restarted the stopped fixture for the last checks.

| Scenario | 1280 × 900 | 800 × 800 |
| --- | --- | --- |
| Enabled from ?disabled, selected weekly and added a third scope | [Selection](dream-480-critic/1280-scopes.png) | [Selection](dream-480-critic/800-scopes.png) |
| ?offline qualification reasons | [Paused](dream-480-critic/1280-paused.png) | [Paused](dream-480-critic/800-paused.png) |
| Saved and returned to Conversation | [Approval](dream-480-critic/1280-approve.png) | [Approval](dream-480-critic/800-approve.png) |
| ?consent&revoked | [Refusal](dream-480-critic/1280-revoked.png) | [Refusal](dream-480-critic/800-revoked.png) |
| ?changed | [Stale grants](dream-480-critic/1280-changed.png) | [Stale grants](dream-480-critic/800-changed.png) |
| Expanded evidence and drafted | [Draft](dream-480-critic/1280-draft.png) | [Draft](dream-480-critic/800-draft.png) |
| Send with failed validation | [Removed](dream-480-critic/1280-withdraw.png) | [Removed](dream-480-critic/800-withdraw.png) |

- **Usability 2/2.** The [design](../../design/dreaming.html) cadence, slider and private suggestion patterns hold. Four source columns become two. No measured horizontal overflow in the visible Dreaming container or document. Checked states across three scopes were off, on and off. All nine mail and calendar checkboxes were disabled.
- **Settings and Conversation consistency 2/2.** Only Weekly, past seven days, Home Assistant appeared for approval. The disclosure names the processing model, count and date, off-site processing, expiry and removal. Approval was disabled until confirming household permission. Decline on ?consent displayed “Optional sources cleared.”
- **Understanding 2/2.** The count is a dated observation. The suggestion offers a reminder and leaves device control alone. The editable draft asks for the reminder without claiming it was scheduled.
- **Clarity and correctness 2/2.** Expanded evidence matched the fictional conversation and three matching lights. For the validation check I intercepted only the fixture module in the browser to return a failed validation after successful draft pickup. Send produced an empty composer and a visible explanation. The fixture still supplied the suggestion.
- **Recovery 1/2.** Refresh after refusal reset permission. Save was blocked until I removed Outlook and selected the new Home Assistant grant. The paused message names the Codex prerequisite without explaining how to qualify. Following the [Law of Proximity](https://lawsofux.com/law-of-proximity/), test a link to qualification instructions beside that reason and check whether an administrator can identify the next step without searching Settings.

This review covers the rendered staged interface. It does not establish daemon enforcement, live model or device results, real delivery, Tauri WebKit behavior or assistive technology support. No household connection, real action, model call or external provider usage was needed.
