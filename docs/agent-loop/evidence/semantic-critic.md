# Independent Desktop review of local Google analysis

**Critic PASS · 9/10.** Reviewed 28 December 2026 on base 72882699 with SHA-1 prefixes 402d1307 for Dreaming.tsx, 023e4759 for dreaming.css and 806a8b13 for the [full App fixture](../../../desktop/test-fixtures/dreaming.tsx). The comparison used the [Dreaming design](../../design/dreaming.md) and its existing scope controls. No separate approved visual mockup of the new checkbox was provided.

I exercised the Vite fixture in an isolated Chromium browser at both 1280 × 860 and 800 × 700, using synthetic owner IPC, no inference, no live connections and no external effects. Reproduce from Desktop with `npm run dev -- --host 127.0.0.1 --port 5287` and the paths below. Screenshots, Playwright CLI script and logs are in the local scratch directory `/private/tmp/semcrit/`. Representative captures for each width use that width followed by `-setting.png`, `-top.png`, `-offered.png`, `-semantic&unavailable.png` and `-error.png`.

| Dimension | Score | What I observed at both sizes |
| --- | --- | --- |
| Usability | 2/2 | In `/test-fixtures/dreaming.html?google`, Settings → Dreaming offered analysis below selected Google sources. Four source columns became two at compact width. The keyboard focus ring remained visible. Scroll reached the actions without overflow or obscured buttons. |
| Settings and Conversation | 2/2 | I added Gmail to weekly Calendar, enabled analysis with Space and saved. Daily stayed unchecked. Back to Alphonse showed a pending approval. The mixed fixture `?consent&semantic&mixed` named the weekly on-device scope separately from daily Gmail. Google confirmation alone did not enable mixed approval. Both confirmations did. |
| Understanding | 2/2 | The consent view explains the Desktop provider's role, Apple's on-device analysis, private Inbox, approved calendar, no Google data sent to Codex and the separate Home Assistant light count sent to the configured provider. Declining `?consent&semantic` displayed clearance of optional sources. |
| Reply presentation | 2/2 | After approval the renewal suggestion qualified uncertainty, expanded to dated Gmail and Calendar entries and stated its local lifetime. Dismiss removed the item. No draft or undo appeared for the private result. |
| Recovery | 1/2 | `?google&unavailable` blocked new enrollment. `?semantic&unavailable` allowed clearing a previous selection and recommended enabling Apple Intelligence. In `?consent&semantic&revoked` failed approval did not claim success, disabled retry and Refresh cleared the prior choice. The generic error did not identify the changed service. |

The [Law of Common Region](https://lawsofux.com/law-of-common-region/) supports grouping scope choices with their consequences. Test repeating the affected scope and service next to Refresh when the daemon knows what changed. On compact displays the scope summary can be above the viewport at the point of approval.

This is a rendered interaction verdict. The example quote and calendar labels do not establish the actual price comparison. No financial calculation, data retention, network isolation, native Tauri behavior, live permission, model output, screen reader or multilingual performance was verified here.

## Final review after disclosure and fixture updates

**Critic PASS · 9/10** on the same base with these SHA-1 values.

- Dreaming.tsx · `f8f2438f0be9fd368611330aba139bb232aafc12`
- dreaming.css · `023e4759bc66c64868ddc97ec0a9c190d3b119c8`
- test-fixtures/dreaming.tsx · `7f4303ac304bb8fe53197618c6a3a2b8528f5942`

I repeated the full interaction matrix at 1280 × 860 and 800 × 700. All five scores above still apply. Both windows showed “Unverified” before the suggestion, generic prompts to review the original dated records, no draft button, no undo after dismissal, and the new next-check cleanup wording. The dates alone may make locating a specific message difficult on a busy day. The existing limitation on generic recovery guidance remains. All 20 Dreaming UI tests passed separately. Revised screenshots, script and results are in `/private/tmp/semcrit/final/`.
