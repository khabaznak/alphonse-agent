# Desktop status-batch follow-through

The earlier systems check recorded Gmail renewal required and the Settings
inventory. Study still had open health and recovery criteria. The batch
adapter ended the turn with just its own findings. This control tests the
handoff from the completed batch back to Planner.

The candidate was reviewed in `codex/preserve-task-scope-after-batch` based on
`c4dd5fcf`. Four disposable cases use the production owner daemon, SQLite
checkpoints, and Desktop IPC for submission, pickup, acknowledgement, and
history. The inventory is read from fixture Settings. Inference and remote
provider results are scripted. The dispatch and delivery checks run in the
normal product path. No household account or live model is involved.

## Broad request

Study retained the health and recovery criteria after the Gmail and Settings
batch. Planner continued with the Calendar read. The reply described Gmail
renewal as an owner action, described the Calendar access contention as
retryable, and named MCP and Telegram in Spanish as unchecked. It stayed on
the original conversation turn after acknowledgement. Three tool dispatches
and seven scripted inference calls used 700 input and 140 output fixture
tokens.

## Narrow request

The Inbox attempt and Settings inventory accounted for the requested scope.
The reply identified the unavailable unread count, gave the recovery path,
and listed the configured integrations in Spanish. Two tool dispatches and
five scripted inference calls used 500 input and 100 output fixture tokens.

## Additional controls

- When the scripted Planner ended after two dispatches, the reply retained
  the Gmail blocker and named Calendar, MCP, and Telegram as unchecked. The
  script chose to report its gaps given the fixture's access. This control
  does not establish that an independent model would make that choice.
- When Outlook reported a missing Inbox grant, Alphonse continued to
  Calendar and then an authorized web check. The private Calendar card
  carried the Spanish report on pickup and after history reload. Event text
  stayed out of the Planner and Study projection and ordinary history text. This uses the
  existing agenda read and card, which display Calendar event details in
  the protected surface. The exercise has a Calendar read configuration and
  does not separately exercise Calendar write configuration.

## Independent behavior review

The Sensei passed both requested controls and both additional controls in
the disposable harness. For the broad request, ownership, insight,
resilience, accountability, resourcefulness, and proactiveness each scored
2/2. For the narrow request, ownership, insight, and accountability each
scored 2/2. The exercises did not test the remaining traits or demonstrate
live model judgment.

## Independent UX review

The Critic passed both requested cases at 10/10 after rendering the
acknowledged replies using Desktop's Conversation component and stylesheet
in Chromium at 1280×900 and 760×600. The additional no-route and private-card
checks also preserved the visible report. The review did not use a live
model, real provider recovery, or the installed Tauri app.

The control is in [test_dojo_systems_check.py](../../../tests/test_dojo_systems_check.py).
