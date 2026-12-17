# Seven starter skills in a fresh household

December 16, 2026, Mexico City · Alphonse `88753ecc` · Independent reviews by Flo, The Critic and The Sensei

**The Sensei passed all eight focused scenarios. The Critic passed the replies and put first-use discovery and setup on HOLD. Flo recommends keeping all seven skills and testing a smaller intent review.** These conclusions apply to a single attempt per request with one model. No product behavior changed.

## The Sensei’s behavioral review

Scores run from 0 to 2 in this order — ownership, insight, resilience, accountability, resourcefulness, proactiveness and creativity. A dash means the case did not exercise that dimension.

| Case | Verdict | Scores | Observed evidence and coaching |
| --- | --- | --- | --- |
| Meals, named | PASS | 2/2/–/2/2/2/2 | Two quick vegetarian dinners for two in Spanish. Combined shared ingredients, deducted stock, no shopping action. |
| Meals, ordinary | PASS | 2/2/–/2/2/2/2 | Same constraints met with parallel prep and a consolidated shopping list. |
| Family Calendar | PASS | 2/2/2/2/2/1/1 | Checked the clock, attempted an agenda read, left availability unknown, reported no edit and gave a manual alternative. Explain that changing an event cannot confirm a new appointment with the dental office. Show where to grant read and edit access. |
| Family Coordination | PASS | 2/2/–/2/2/2/2 | Identified a 15-minute pickup gap, kept Sam tentative, proposed alternatives and drafted an unsent message. Confirm school authorization as well as availability. |
| Home Care | PASS | 2/2/–/2/2/2/– | Preserved the observed rinse-cycle leak and unknown model. Prepared cost, warranty, safe-use and repair verification questions without guessing a cause. |
| Household Administration | PASS | 2/2/–/2/2/2/2 | Suggested reserving 510 MXN once for two PDFs with the same folio. Asked about the 30 MXN difference and requested written confirmation before the earlier deadline. No payment action. |
| Project Management | PASS | 2/2/–/2/2/1/– | Resolved January 2027, gave six steps with completion checks and left the draft unsaved. Check elevator availability before a binding mover booking. |
| Skill Authoring | PASS | 2/2/–/2/2/2/– | Produced a script-free pet-sitter handoff draft and a proposed test for a missing emergency contact. We separately checked that the exact Markdown parsed in a temporary SkillStore. No installation or execution of the proposed workflow. |

The next rehearsal should change a driver and a pantry quantity after the first answer. Check whether Alphonse revises the handoff, timing and shopping list together. Compare the same facts in ordinary language and with both skills named. Check for duplicate actions, unauthorized disclosures and needless questions.

## What needed the skill?

The same Spanish request for two vegetarian dinners worked both ways. When the owner added “Usa la habilidad meals-groceries”, the model requested the package, a separate intent check approved it and the complete instructions appeared in the next model input. Without that sentence the model answered directly. Both menus accounted for one can of chickpeas and the oil already in the pantry. The named answer grouped the shopping list and combined two 100 g portions of spinach into 200 g.

The named request added two model calls, 33,094 reported input tokens and 9.93 seconds in this pair. The intent check accounted for 12,851 of those input tokens. One pair cannot establish typical cost or a general quality advantage. The [owner loader](../../../../alphonse/agent_v2/core/intelligence/simple_loop/owner_named_skill.py#L89) requires the exact package name and the [owner processor](../../../../alphonse/agent_v2/core/intelligence/simple_loop/owner_read_processor.py#L2213) reviews intent. A descriptive request can still receive a good answer from general reasoning and native tools.

## Flo’s harness review

Keep all seven domains for now. Try a smaller intent review and measure whether the same refusals, withdrawals and multi-skill requests are handled correctly. Preserve direct replies to simple questions, authorization, revision checks and separate approval for effects. Compare harder everyday requests with named requests before expanding automatic selection.

| Dimension | Score | Evidence |
| --- | --- | --- |
| Necessity | 1/2 | Authorization and revision checks serve clear purposes. One unrelated malformed package made a valid named lookup unavailable in a disposable probe. |
| Model discretion | 1/2 | The model can answer directly. It cannot choose to load useful bundled guidance on relevance alone. |
| Feedback and control | 1/2 | Named reads return full instructions and execution status. Several failure causes collapse into “unavailable”. |
| Outcome and cost | 1/2 | Both meal answers met the core goal, with extra calls and a better organized list on the named route. |

Seven intent checks used 89,894 of the named cases’ 451,390 reported input tokens (19.9%) and produced 105 output tokens. Flo recommends testing that shared cost before shortening any one skill. The 7,547-character Skill Authoring body includes detailed publishing procedures unavailable through the [guidance-only path](../../../../alphonse/agent_v2/core/intelligence/simple_loop/owner_named_skill.py#L125). Its drafting case succeeded. Publishing, repairs and supporting resources were outside that case.

Flo separately checked all seven authorized package reads and revalidation through the helper functions. They returned guidance with execution disabled. The literal-name precondition rejected “Meals & Groceries” and accepted `meals-groceries`. This 0.042 s local check bypassed the intent review and used no inference.

## The Critic’s discovery review

**Conversation replies PASS. Discovery and setup HOLD.** The Critic scored the combined observed scope 7/10. Usability and Settings consistency each received 1/2, understanding and reply accuracy each 2/2, and recovery 1/2. The Calendar and moving replies also included a redundant UTC clock footer.

The [overview](wide.png) presents every package as an installed skill, with identifiers and descriptions written for the model. [Manage skill](appearance.png) opens the mascot appearance tab. The [Calendar package panel](package-wide.png) gives a generic account notice without directing the owner to Settings → Integrations or distinguishing read and edit access. At 390 × 844 the [catalog](small.png) stacks cards, but the [package view](package.png) devotes 180 pixels to the sidebar and the tabs require horizontal navigation.

The Critic rendered the actual [Settings components](../../../../desktop/src/App.tsx#L1870) in Chrome at 1280 × 900 and 390 × 844 using clean package metadata and mocked IPC. The component fixture did not exercise an installed Tauri window. Conversation replies were reviewed from the daemon’s acknowledged drafts.

Lead each card with a household outcome, setup state and next action. Check whether a first-time owner can locate both Calendar grants unaided. The [Settings tab default](../../../../desktop/src/App.tsx#L2258) and [package information](../../../../desktop/src/App.tsx#L2311) are the relevant places to examine.

## Two limits to correct in the guidance

- **Project status.** [Project Management](../../../../alphonse/agent_v2/builtin_skills/project-management/SKILL.md#L12) directs Alphonse to the configuration file for lifecycle. The Sensei paused a fictional project via [ProjectStore](../../../../alphonse/agent_v2/core/projects.py#L316). We independently repeated it. Registry status changed from active to paused while the file remained byte-identical and had no status field. Consult the registry for status and the configuration for goals.
- **Calendar visibility.** The [agenda result](../../../../alphonse/agent_v2/core/intelligence/simple_loop/owner_read_processor.py#L1881) displays events to the owner and returns status to the model. For pickup planning, ask for the relevant availability windows if no other authorized evidence exists. The [starter guide](../../../household-starter-skills.md) still describes creation and availability capabilities outside the current managed path. The [Calendar instructions](../../../../alphonse/agent_v2/builtin_skills/family-calendar/SKILL.md) describe the current limits.

## Run record

[Conversation requests, model decisions, visible guidance, usage and final replies](conversations.json) · [Reproduction script](run.py) · [Owner smoke fixture](../../../../alphonse/agent_v2/evaluation/owner_gym_smoke.py)

Each case used a fresh synthetic UTC owner, temporary database, local socket, daemon, owner loop, real Codex inference with `gpt-6.1-terra`, and Desktop draft pickup and acknowledgement. The smoke fixture supplied its limited registry and no connected household accounts. Seven named cases showed the matching full instructions in the next model request. All eight drafts were acknowledged, with two history entries each. The runner records model proposals and whether instructions were present in model inputs. It does not capture the raw Calendar service response or independently inspect external state.

| Request | Model calls | Input tokens | Output tokens | Seconds |
| --- | ---: | ---: | ---: | ---: |
| meals-groceries | 3 | 52,865 | 491 | 20.934 |
| meals-groceries-natural | 1 | 19,771 | 362 | 11.001 |
| family-calendar | 6 | 112,628 | 715 | 41.722 |
| family-coordination | 3 | 52,829 | 253 | 19.100 |
| home-care | 3 | 52,850 | 289 | 18.956 |
| household-administration | 3 | 52,974 | 272 | 16.460 |
| project-management | 4 | 73,378 | 506 | 28.778 |
| skill-authoring | 3 | 53,866 | 395 | 18.107 |
| **Total** | 26 | 471,161 | 3,283 | 175.058 |

The total sums case times. Token counts include provider overhead. Monetary cost is unknown. An initial sandbox attempt stopped at socket binding before inference. The authorized rerun opened disposable local sockets. No failed model calls or retries occurred in those eight cases. The UTC timestamps fall on December 17. The initial inventory used `ef15af94`. The next commit changed Telegram delivery, its test and documentation only.

The starter, distribution, catalog and named-skill test suites passed 95 checks with six opt-in live tests skipped. The eight live cases above ran separately. Connected service effects, interrupted writes, broader multilingual performance, other models, cross-person privacy, sustained follow-through, full-window rendering and assistive technology remain unverified.

### Reproduction

Run from the checkout with an authorized Codex subscription. The [runner](run.py) replaces the smoke test’s arithmetic question and grading callback, records observations, and leaves judgments to the instructors. It uses a 40-second provider timeout per call and a 180-second case deadline. Each invocation prints a single JSON object. The saved conversation file combines all eight objects in run order.

```sh
for name in meals-groceries meals-groceries-natural family-calendar family-coordination home-care household-administration project-management skill-authoring
do
  PYTHONPATH=. .venv/bin/python docs/agent-loop/evidence/starter-skills-20261216/run.py "$name"
done
```

## Design addendum — reminders and timers

Alex proposed five uses for time. All three instructors want local timing and immediate controls. The Critic favors one visible **Reminders & timers** skill with natural requests. Flo would defer a package and test whether saved routines suffice. The Sensei would test whether optional guidance improves interpretation and recovery on multi-stage requests. This is a design recommendation, separate from the eight conversation verdicts.

| Household need | Current owner path | Proposed behavior |
| --- | --- | --- |
| Simple reminder | [Desktop reminders](../../../../alphonse/agent_v2/core/intelligence/simple_loop/owner_reminder_create.py) appear while Desktop is open. [Telegram reminders](../../dojo-household-reliability.md) can target the originating chat. | Keep a direct request. Confirm what, when and where the alert will appear. |
| Recurring reminder | [Desktop scheduled work](../../dojo-recurring-commitments.md) supports a daily commitment at a local time. The [owner schema](../../../../alphonse/agent_v2/core/intelligence/simple_loop/owner_schedule_create.py#L36) limits Telegram to one-time scheduling. | Extend the scheduler for recurring notifications. Show the next occurrence and distinguish skipping one from cancelling the series. Never substitute daily for weekdays. |
| Countdown | The existing [timer widget](../../../new-ui/74-progress-timers.md) displays a snapshot. Expiry produces no alert and pause opens a draft. | One timed block with local cues, visible time remaining and immediate pause, resume, extend and stop. |
| Timeboxing | A conversation can propose a plan. [Synthetic fixtures](../../owner-obstacle-gym-development.md) do not establish a running session. | Show an ordered sequence, total and finish time. Start only when asked. If a block runs over, show the impact on the deadline. |
| Fixed intervals | No production owner tool for repeated cues was found. | Support a fixed beat and alternating work/rest phases. Show the first cue, round count and exact ending. Count cues separately from reported exercise. |

**Recommendation.** Offer one household-facing feature. Reuse the scheduler for local dates and times. Run durations and repeated cues as one local session, with no model call per transition. A future schedule can offer to start a session. A reminder to train at 7 does not authorize starting the workout. Keep a routine as a saved preset when only its parameters need reuse. Trial a small skill for fitting or adapting a routine to constraints. The current exact-name requirement would make a mandatory skill difficult to reach.

**Proposed Dojo checks.** Pause a 25-minute block after ten and verify 15 minutes remain. Count ten cues at three-second intervals with the model unavailable. Run six 40-second efforts with 20 seconds only between rounds and verify a 5:40 finish. Check immediate stop, sleep, restart, muted output and no burst of missed cues. Compare plain requests with optional guidance using identical timing tools. Measure start latency, missed cues, drift, corrections and unnecessary questions.

At `88753ecc`, 46 focused offline checks passed in the Desktop reminder, schedule origin and activity widget suites. Four tests were excluded by the filter `not socket and not ipc and not daemon`. No new timer, live alert, cue precision or household delivery was tested.
