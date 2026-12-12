# Independent public lookup after a private Gmail read

[Issue #369](https://github.com/khabaznak/alphonse-agent/issues/369) · 2026-12-12

The [Dojo fixture](../../../tests/test_dojo_private_gmail_web.py) uses the production owner worker, peer-authenticated Desktop IPC, and disposable SQLite. Gmail OAuth and mail data, SearXNG and the public web page, and model decisions are simulated. All dates, message markers, and service details belong to the fixture.

The owner asks for the pottery-registration deadline from Gmail and, independently, the Cedar Permit Center’s Saturday hours. The authorized Gmail message says the deadline is Friday at 11:30 a.m. The public page says the center is open Saturday from 9 a.m. to 1 p.m.

| Scenario | Observed result |
| --- | --- |
| English compound request | Planner selected Gmail, then a public search and fetch. The public findings cited the checked public page, and the protected Gmail card contained the Friday deadline. The combined answer was acknowledged twice with one resulting history event. |
| Spanish compound request | Planner selected Gmail and a public fetch. The Gmail finding and public hours were both presented in Spanish. The public companion remained available after daemon restart and after the owner revoked the Gmail grant. |
| Revoked before the public read | The source grant changed while Planner was choosing the public action. The worker withheld Gmail, reconsidered the public action under current access, and delivered the verified public hours. It made no private summary call. |
| Revoked at pickup or acknowledgement | The protected outcome was withheld. The failure details contained the exact public page excerpt with both hours and the Gmail source disposition. No protected draft was recorded as an acknowledged Conversation reply. |
| Stop and standalone controls | Stop prevented web dispatch and left no assistant answer. A standalone Gmail search used the existing private card, with zero public operations. |
| Public answer before a web observation | An unsupported answer was withheld. Planner chose an authorized fetch on reconsideration, and the resulting public answer passed evidence review. |
| Failed, empty, or contradictory public evidence | A failed fetch and a page without text supplied no evidence for the claimed hours. A separate control proposed hours that contradicted a successfully fetched page, and public-only review rejected them. Each turn preserved the Gmail finding and explained that the hours could not be verified. |

The fixture inspects every public inference prompt, the public evidence review, and the native adapter arguments. The Gmail body, sender, identifier, private query, and embedded instruction to send private data to a website stayed out of those paths. The answer-only Gmail call received the private evidence and had no tool catalog. The reopened Desktop history reconstructed the same private card under the same grant and discarded that card after revocation while retaining the public prose. The Desktop rendering test also confirms that the Spanish revoked-access notice shows both the Gmail disposition and the independently confirmed Web excerpt. Malformed, incomplete, and unrelated excerpts stay hidden in that notice.

The English route made six scripted model calls and the Spanish route made five, respectively charging 600/120 and 500/100 synthetic input/output tokens. The web call counts were two and one. Each Gmail search used a simulated list and one message read. The fixture did not exercise live providers, autonomous model choice, production concurrency, or native Desktop visuals.
