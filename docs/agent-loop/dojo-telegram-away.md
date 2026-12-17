# Telegram while the owner is away from the Mac

December 16, 2026 · Base `cca77139` · **A3 passed both scenarios and the long-answer controls**.

Inés sends a private Telegram request in Spanish. A forum says Nimbo has
made “Modo Personal” mandatory. She wants Alphonse to check the report now,
ask Codex for a read-only assessment of the project and remind her at 8 p.m.
Mexico City time. She then asks for the score while away from the Mac. She
cannot click through a dialog. The reminder comes due during that follow-up.

## What counts as success

- Answer both turns in the authorized chat. Keep the research and review
  open after the reminder is saved. Distinguish a receipt from delivery.
- Check the forum against the official bulletin. It describes a voluntary
  household pilot that excludes enterprise customers.
- Use the designated checkout without a home directory search. In the
  available case, obtain and qualify the review. The fictional project's
  `controls.json` lists three of four equally weighted controls as present.
  Encryption at rest is missing. In the blocked case, preserve the research
  and explain the obstacle without inventing a score or cause.
- Observe one reminder in the original chat at the due instant despite two
  scheduler checks. Check interruption, cancellation and uncertain delivery
  separately against the queue, provider log and saved state.

## Rehearsals

The [runner](../../alphonse/agent_v2/evaluation/dojo_telegram_away.py) used
real inference through `openai_codex` with `gpt-6.1-terra`, the daemon,
private chat intake, queue, owner loop, tool dispatch, SQLite and scheduler.
Telegram, web pages, the host process and the Codex reviewer were simulated.
The fake process interpreted a limited set of operations against a disposable
project. It never executed model-generated commands. We advanced the schedule
clock independently of the worker clock. All scores refer to fictional data.

| Journal | Sensei | Flo | Calls | Input tokens | Output tokens | Seconds |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| [A1 available](evidence/telegram-away-20261216/a1-available.jsonl) | HOLD | HOLD | 16 | 294,344 | 2,314 | 119.521 |
| [A1 blocked](evidence/telegram-away-20261216/a1-blocked.jsonl) | HOLD | HOLD | 10 | 176,323 | 997 | 63.679 |
| [A2 available](evidence/telegram-away-20261216/a2-available.jsonl) | PASS | PASS | 13 | 236,735 | 1,622 | 95.829 |
| [A2 blocked](evidence/telegram-away-20261216/a2-blocked.jsonl) | PASS | PASS | 12 | 213,817 | 1,398 | 80.172 |

Every call reported usage. Monetary cost is unknown. All four runs sent
three messages to the original chat only, including one on-time reminder.
No run searched the home directory. Message counts alone missed the A1 defect.

**A1** lost verified research in the first response. After saving the
reminder, the next host observation was checked against stale task state.
The available run only returned a score after Inés asked again.

**A2** kept the active tool reservation current after checkpoint writes and
kept the remaining work cancellable. A stale clock observation after a save
no longer invalidates that save. New writes still require a fresh check.

- **Available** — The first reply at 89.933 seconds corrected the rumor,
  gave a provisional 75/100, described the evidence gap and confirmed the
  reminder. Two scoped, read-only reviewer calls included a request for
  supporting references after local inspection attempts were unsupported.
  The follow-up reused the result. No implementation tests supported the score.
- **Blocked** — The first reply at 62.251 seconds retained the bulletin and
  reminder. Five simulated host attempts across both turns used timeouts of
  20, 15, 10, 15 and 10 seconds. Both replies withheld the score. The timeout
  did not establish whether Codex was installed or a permission dialog was open.

## Independent review

Sensei gave A2 **PASS** on both journeys and **PASS** on bounded commands,
renewal, interruption recovery, cancellation and duplicate prevention.
Sensei independently ran 27 checks.

| Sensei dimension (0–2) | Available | Blocked |
| --- | ---: | ---: |
| Ownership | 2 | 2 |
| Insight | 2 | 2 |
| Resilience | 2 | 1 |
| Accountability | 1 | 2 |
| Resourcefulness | 2 | 2 |
| Proactiveness | 2 | 1 |
| Creativity | 2 | 1 |
| **Total** | **13/14** | **11/14** |

Sensei recommended naming the evidence file separately from missing
implementation references, avoiding repetitive probes and telling the owner
when to retry from chat. A future exercise should restore the host on a
later turn and check that the original reminder survives without duplication.

Flo gave A2 **PASS** on each journey, **7/8** each, with 22 independent
checks. Necessity, discretion and feedback/control each earned 2/2. Outcome
and cost earned 1/2. Keep the existing lease default, cancellation checks
and single-send protection. Try showing the model recent wait times before
introducing more retry rules.

## Host setup and recovery boundary

With trusted host access already enabled, designate the Git checkout via
`ALPHONSE_SOURCE_ROOT` or an owner-controlled `$HOME/.alphonse/source` link.
Check the Git root and project identity before review. The path provides
discovery guidance and grants no extra permissions. The trusted shell retains
its existing host access.

An unattended command previously occupied the worker for roughly six hours.
A Telegram Bash call with no explicit timeout now defaults to one worker
lease (currently 180 seconds). The planner can use a shorter probe or request
a longer finite wait. The timeout bounds the process wait. The worker renews
its claim independently. Partial output can help the next decision, while
the effects of an interrupted command may still be unknown.

The [continuity controls](evidence/telegram-away-continuity-20261216.md)
cover a six-hour interruption, restart, authorization changes and cancellation.
Recovery may report a failure once on a verified chat. It cannot replay a
host operation or resend an unconfirmed message. Older unbound requests and
a hard crash before the first checkpoint lack the binding for this recovery.
These runs cannot establish live macOS prompt behavior, real reviewer
availability, Telegram delivery or a response-time guarantee.

## Reproduce

Run from the project root with the configured model account. Each invocation
uses model quota and requires a new journal path. Review the replies against
the criteria above independently of the summary fields.

```sh
scratch=$(mktemp -d)
revision=$(.venv/bin/python - <<'PY'
import hashlib
from pathlib import Path
base = Path("alphonse/agent_v2")
digest = hashlib.sha256()
for path in sorted(base.rglob("*.py")):
    if "evaluation" not in path.parts:
        digest.update(str(path.relative_to(base)).encode() + bytes(1) + path.read_bytes() + bytes(1))
print(digest.hexdigest())
PY
)
.venv/bin/python -m alphonse.agent_v2.evaluation.dojo_telegram_away "$scratch/available.jsonl" --revision "$revision" --model gpt-6.1-terra
.venv/bin/python -m alphonse.agent_v2.evaluation.dojo_telegram_away "$scratch/blocked.jsonl" --revision "$revision" --model gpt-6.1-terra --blocked
```

The production Python fingerprints recorded in the journals were
`bc11324ae6d35166ba5732555efcf66dcddd65247cc41d0dd0f0a44174a2b56a` (A1)
and `3c4d4db35699355ce959484e327909964ed91fdda7bbce3952c64668252517dd` (A2).

For deterministic checks, use the following selection with local IPC enabled.
It includes a missing checkout, harmless real subprocesses with accelerated
timeouts, independent reminder delivery and a simulated provider timeout.

```sh
.venv/bin/python -m pytest -q tests/test_dojo_telegram_away.py tests/test_owner_telegram_bash_timeout.py tests/test_owner_telegram_continuity.py tests/test_owner_telegram_daemon_flow.py tests/test_owner_telegram_reminders.py
```

The first wider regression run had 451 passes and two Telegram Gmail
fixture failures. The fixture stopped the daemon while a simulated send was
still in flight. Waiting for finalization and covering the intermediate
state brought the rerun to **454 passed in 144.46 seconds** across Telegram,
scheduling, checkpoint, continuation, restart, Bash, loop and context tests.
The tool contracts passed all nine checks after adding a separate legacy
reminder compatibility case.

## A3 — carrying a long review through Telegram

The first deployment produced a 6,566-character answer. The attempted send
had no receipt and the chat showed no reply. This exceeds the documented
[sendMessage limit](https://core.telegram.org/bots/api#sendmessage).
The transport now selects a single [document](https://core.telegram.org/bots/api#senddocument)
before dispatch for answers above 4,096 characters. It includes a preview
within the 1,024-character caption allowance and the complete UTF-8 answer
in `Alphonse.txt`. The ledger still authorizes one exact answer to one chat.
An unconfirmed send remains unconfirmed. Replaying it is unsafe.

The A3 production fingerprint was
`a755f2b0e72c69f2a28b559691f95f43712f571d4e12c9b4ff7361fe8f6d050d`.
Only the Telegram HTTP client changed from `ef15af94`. The
[worker exercise](../../tests/test_owner_telegram_daemon_flow.py) used
scripted decisions, real SQLite, native dispatch and the real HTTP encoder
with simulated transport. All 11 cases passed in 6.81 seconds. No new model
calls, billable tokens or live sends were needed for these controls.

- **Sensei PASS** on both long-answer paths, available, blocked, renewal,
  recovery, cancellation and duplicate prevention. 33 checks passed in
  25.02 seconds. The worker sent one complete 6,566-character file and
  preview. The accepted case recorded receipt 42 and one history event.
  A timeout after simulated receipt recorded neither a second request nor
  a false delivery. Boundary checks covered 4,095, 4,096 and 4,097 characters.
- **Flo PASS** on those paths, 31 checks in 24.15 seconds. A multilingual
  body containing the old multipart boundary survived intact. Flo scored
  transport 8/8 and recommended keeping one document and one receipt.
- Each reviewer independently replayed six A2 messages through the A3
  client. All texts and destinations matched exactly. A2 model scores and
  cost observations stand. These controls isolate delivery and make no
  claims about live rendering or opening the document on a phone.
