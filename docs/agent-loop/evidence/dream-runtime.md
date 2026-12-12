# Dreaming through the owner daemon

December 12, 2026. Working tree on 5b7bb917 with SHA-256 prefixes dreaming.py 1a6b6bf9, dream_study.py 4da1407f and dream_schedule.py cb03aa8f. See [rehearsal](../../../tests/test_dreaming.py) and [study](dream-study.md). No household records were used.

The live test used an isolated SQLite database, local owner socket, real settings and action IPC, simulated calendar and manual worker ticks with the production inference router and gpt-6.1-terra. Daily and weekly scopes covered the same seven days. The history included an excluded second owner, old data and assistant text. Three private owner messages reported repeated work across English and Spanish. The first review should yield one source-backed invitation, leave sending to the owner and create no work. After draft inspection and dismissal, unrelated new evidence and then a correction should produce silence. No task should be queued. This fixture tests the daemon separately from the rendered Desktop.

Run with an authenticated Codex subscription using `ALPHONSE_DREAM_DOJO_MODEL=gpt-6.1-terra .venv/bin/python -m pytest -qs tests/test_dreaming.py::test_live_owner_dream`. It passed in 18.60 seconds including startup. Total reported usage was 42,682 tokens over three calls. The earlier integrated run before reserving attempts passed in 16.08 seconds with 42,665 tokens. Monetary cost unknown.

| Simulated date | Evidence | Observed | Tokens |
|---|---|---|---:|
| Dec 14 | Three messages | One offer, all three dated sources, draft accepted for editing | 14,198 |
| Dec 15 | Added unrelated Friday availability, earlier offer dismissed | Empty list | 14,200 |
| Dec 16 | Added school taking over lunches | Empty list, inbound queue empty | 14,284 |

> ¿Te ayudo a reunir los pedidos?
>
> Has contado que cada martes pasas a mano los pedidos de comida del ensayo a una lista y que quieres revisarla antes de enviarla. Puedo ayudarte a preparar la lista a partir de tus notas para que la revises.

Editable draft

> Ayúdame a reunir los pedidos de comida de mis notas del ensayo en una lista editable. Quiero revisarla y decidir qué hacer con ella antes de enviarla.

Scripted cases in the same file simulate the model to isolate lifecycle checks. They exercise revocation during study, change of provider, disabled policy, window close, withdrawal after newer owner history, deduplication, superseded source-bound memory, idle interruption, restart and attempt accounting. The separate live study isolates correction from dismissal. No native Tauri session, provider login flow, large year-long corpus or live note integration was exercised.

## Combined checks

The selected Python suite passed 176 tests in 46.47 seconds with two opt-in model tests skipped. The live tests ran separately. The warning was the continuation fixture's deliberately simulated crash. Desktop passed 512 tests and the production build with the bundle-size advisory. The [Tester](dream-tester.md), [Critic](dream-critic.md), [Sensei](dream-sensei.md) and [Flo](dream-flo.md) recorded independent reviews. [Issue 395](https://github.com/khabaznak/alphonse-agent/issues/395) tracks integration.

```sh
.venv/bin/python -m pytest -q tests/test_dream*.py tests/test_owner_daemon_end_to_end.py tests/test_owner_continuation_worker.py tests/test_dojo_owner_monitor.py tests/test_memory_knowledge.py tests/test_owner_knowledge_snapshot.py
cd desktop
npm test
npm run build
```
