# Offline checks and limitations

No configured model was selected for these pytest suites. Each uses scripted decisions or local validators. Counts below are test outcomes, independent of the configured Dojo turns. See [exact files and commands](reproduce.md).

| Run | Passed | Failed | Skipped |
| --- | ---: | ---: | ---: |
| Provider, registry, routing, System One, owner processor and Dojo controls | 194 | 4 | 6 |
| Broader suite with catalog measurement | 361 | 25 | 1 |
| [Only the 25 failures](offline-recheck.txt), original tests without measurement | 7 | 18 | 0 |

An initial sandboxed run of the first group had 184 passes, 14 failures and 6 skips. Ten Unix socket failures disappeared when local IPC was available. The two full groups then ran 591 cases with 555 passes, 29 failures and 7 opt-in skips. Counting each case once and taking its last result on **unmodified tests**, 22 failures remained. No production or tracked test file was patched. The checkout moved from `fd4387ca` to `ad8b5ae8` during the first group of checks. The broader suite and rechecks ran after the update.

## Triage

| Cases | Observation | What it establishes |
| --- | --- | --- |
| 3 router tests | [The chooser tests](../../../../tests/test_router_candidate_chooser.py) reserve 4,096 bytes. A blank generic request already measures 4,386 before the provider adds 130 bytes. | Preflight prevents the intended usage, invalid-tool and identity assertions from running. A disposable copy using 8,192 reached and passed the tests. Measure rendered size separately from guard behavior. |
| 1 owner memory test | [The assertion](../../../../tests/test_owner_read_processor.py#L116) expects lowercase “conversation” while the rendered description spells “Conversation”. | The test passed in a temporary copy correcting only case. Test the allowed source types and evidence projection directly. All five selected cases in the temporary diagnostic passed, including the existing before-change identity control. |
| 10 named skill cases | [Five forms](../../../../tests/test_owner_named_skill.py#L221) of reversal or conditional request, each with two restore settings, reached ready when the test expected no draft. | In an instrumented reversal copy, the scripted model returned “Try seasonal vegetables.” after the refused proposal. The skill instruction was absent from its inputs. A ready draft alone does not prove unauthorized activation. Check both disclosure and whether the response honors the withdrawal. |
| 7 failure-recovery cases | [The scripted provider](../../../../tests/test_owner_failure_recovery.py#L82) assumes the follow-up arrives by a fixed call number. In the traced blocked case, a third work request arrived without `suggested_followup`. The scripted assertion raised a provider error. A no-observation case received unexpected partial recovery metadata. | Distinguish changed recovery behavior from brittle scripts. Key fixtures to actual decision purpose and evidence and verify cancellation and unsupported-effect handling separately. |
| 1 stale schedule clarification | [The stale case](../../../../tests/test_dojo_owner_schedule_clarification.py) expected `reply_question_stale`. The call failed with `evidence_access_unverified` and no matching schedule reason. | A denial occurred. The intended stale-reply diagnosis remains unverified. Keep the no-commit check independent of display wording. |
| 1 Gmail review, 6 compound Inbox checks | A check against the literal digits 22 matched a timestamp fraction. Six Outlook/Gmail/Settings tests timed out. All seven passed individually in the uninstrumented recheck batch. | The timestamp assertion is brittle. The timeouts were not reproduced. Neither outcome measures configured GPT quality. |

Recheck the broader suite's original failures without the collector using a fresh temporary directory.

```sh
audit=docs/agent-loop/evidence/prompt-audit-20261212
.venv/bin/python -m pytest -q --tb=short @"$audit/offline-recheck.txt" --basetemp="$(mktemp -d /tmp/pb.XXXXXX)"
```

Use the [recorded catalog observations](catalogs.json) to prioritize fixes, not as representative usage frequencies. A disabled feature or a failure in a scripted test does not by itself show a model defect.
