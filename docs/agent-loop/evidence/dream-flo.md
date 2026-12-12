# Flo’s review of Dreaming · 12 December 2026

**PASS for the unattended retry safeguard.** This resolves my earlier HOLD. A change in history during inference could previously cause a fresh full review on every poll without accounting for the discarded attempt. In [Dreaming.tick](../../../alphonse/agent_v2/dreaming.py) (SHA-256 `1a6b6bf928ebfc4738e814e86b7e914ec9b0f84884a5c426b699d0f52c881727`), the first eligibility check inside [study](../../../alphonse/agent_v2/dream_study.py) rechecks evidence and commits the due occurrence before provider dispatch. Further cancellation checks leave that reservation intact. Keep this distinction between waiting for permission and spending an opportunity to run.

I independently ran the following offline checks on the working tree based on `5b7bb9174469ef899e83e8d6b20c9dae8005a28e`.

```sh
.venv/bin/python -m pytest -q tests/test_dreaming.py tests/test_dream_study.py tests/test_dream_schedule.py -k 'not live'
```

The sandbox blocked local socket creation in nine fixtures. With local IPC permitted, 53 passed in 5.26 seconds and two live tests were deselected. The [daemon fixtures](../../../tests/test_dreaming.py) use disposable storage, a controlled clock, manual ticks and scripted inference.

- A correction during inference produced no visible offer. Two ticks yielded one request and the status retained the simulated 100 tokens.
- Busy foreground work delayed dispatch. Activity returning during inference triggered cancellation. Once idle again, a further tick left the count at one request, with no offer and an interruption status.

| Dimension | Score | Evidence |
|---|---:|---|
| Necessity | 2 | The [live study](dream-study.md) recorded 13,818 input tokens even for one spam record. Avoiding unrequested repeats matters. |
| Model discretion | 1 | The model can stay silent and choose useful work. Shared citation IDs can still suppress distinct ideas. |
| Feedback and control | 1 | Changed history retains reported usage. Interruption reports uncertainty but can lose returned counts. Only the latest status is visible. |
| Outcome and cost | 2 | Both targeted tests prevent repeat dispatch for the same occurrence while withholding stale results. |

The reservation can skip a review if the daemon dies immediately before dispatch. Recovery waits for the next scheduled occurrence, potentially a year away. Keep this conservative tradeoff unless observed missed reviews justify an explicit owner retry. The tests establish application dispatch counts only. Actual billing, crash recovery in this interval, long-window latency and provider-internal retries remain unverified.

Next, test a dismissed chore with new evidence after an unrelated old record rolls out of scope. The model may no longer receive the prior offer. Compare with a distinct chore supported by the same citations before changing suppression. Measure listing cost with many dismissals because revalidating historical snapshots under a write lock could delay foreground work.
