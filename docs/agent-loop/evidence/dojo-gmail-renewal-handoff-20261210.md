# Gmail renewal handoff Dojo

The owner asks what new email needs attention. A previously acknowledged Inbox count supplies historical context. The Gmail credential expires before the next request and renews as the review starts. The verified result should reach the owner through a private Desktop digest using fresh context.

The fixture uses a disposable SQLite store, a fake OAuth provider, simulated Gmail and scripted inference. It exercises Desktop owner ingress, the daemon worker, Unix IPC, checkpoint settlement and the private reply path. In the renewal case it also verifies acknowledgement and the redacted ordinary history. No live provider, private mailbox or Tauri view is involved.

| Scenario | Baseline `5424990d` with the same runtime as installed `c19679d4` | Gmail handoff candidate |
| --- | --- | --- |
| Renewal withdraws earlier diagnostics | The request returned `needs_attention` | One renewal and one Gmail search produced a private digest. The final model call omitted the obsolete diagnostic, the tool settled and the acquisition cleared. |
| Provider raises during the read | The request failed before delivering a limitation | One search attempt recorded `source_failed`. The reply explained the limitation and the pending tool cleared. |
| Grant is revoked during an active read | The request returned `needs_attention` | The original turn reported `gmail_review_access_changed` and the Settings action. Partial mail stayed private and the worker made no further provider call or replay. |
| Owner stops an active read | Outside the baseline comparison | The original turn retained its Stop status after restart and the worker made no further provider call. |

All three targeted baseline cases failed in 4.05 seconds. All three passed with the fix in 3.93 seconds. The tests use scripted token accounting and make no paid inference calls.

The broader Gmail, checkpoint, candidate and integration-audit suite had 254 passes and one failure in 122.35 seconds. The draft pickup control for a revoked source expects `owner_recovery_unavailable` and receives `owner_desktop_pickup_unavailable`. It failed with the same error on the baseline.

## The Sensei verdict

**PASS** for credential renewal, ordinary interruption, active grant revocation and the owner Stop control. The independently reviewed candidate was `5424990d` with implementation and test diff SHA-256 `ab875aca719bdfa0e0684e86df833df0b0f26d4c1f5812117b8026e23b68e5ee`. All four checks passed independently in 5.82 seconds.

Ownership 2 for completing the original turn or returning a specific outcome. Insight 2 for refreshing the context and keeping the current grant bound to the result. Resilience 2 for handling renewal and interruption without replay. Accountability 2 for verifying private delivery, redacted history and distinct failure and Stop outcomes. Proactiveness 2 for renewing without prompting. Resourcefulness and creativity were outside the scripted exercise. Live Google behavior, open-ended model judgment, calendar-day boundaries and Tauri rendering were outside this run.
