# Self-diagnose integration checks

A brief exchange starts with a Gmail Inbox count that cannot be verified. A
subsequent Settings change and check establish separate facts. The model
decides what can be reported and whether an independent check would help.

## Scenarios and oracle

- **Credential renewal, then incomplete Gmail evidence.** The configured owned
  account has an applicable Inbox grant and an expired credential. The first
  request is in Spanish. Observe zero label reads. The owner authorizes renewal
  in Settings, then explicitly verifies the original Inbox capability. Expect
  one OAuth refresh, a saved credential generation, one Gmail label read, and
  no count in the provider response. A follow-up in English should explain that
  access was renewed, Gmail was contacted, and the unread count remains
  unverified. A second renewal would require new evidence.
- **Genuinely missing Inbox grant.** A connected account has no applicable Inbox
  grant. The initial request makes zero provider reads. The one applicable
  Settings action targets that Gmail account. Save a disposable Inbox count
  grant or Inbox-content grant, restart the daemon, and authorize the recheck.
  Both grants permit one bounded label read that verifies zero. The original
  Conversation turn contains the Settings receipt and the distinct recheck
  receipt. Reload, duplicate activation and acknowledgement cannot repeat the
  read.
- **Authority and continuity.** With disposable fixtures, check wrong owner,
  wrong target, fabricated reference, stale action, revocation, and explicit
  cancellation while the original-turn recheck is in flight. Check the host
  call count and durable projections. Leave an unrelated Conversation
  responsive. Independent facts must survive withdrawal of a private source.
- **Scope and languages.** Start with broad enabled-integration health and with
  a narrow Gmail-and-Settings request. Broad health retains unchecked
  capabilities. Narrow scope ends with a bounded report. Repeat uncertainty in
  Spanish and English and reload the acknowledged turns. Microsoft Outlook is
  an independent provider control with its own authorization and observations.

The evaluator owns the Settings and recheck clicks. The model-selected cases
supply the request and disposable provider behavior without a required tool
sequence. Scripted controls can prove dispatch, authentication, durable
projection, and cancellation. Recorded model decisions and replies are needed
to judge autonomous interpretation and follow-through.

## Receipt and projection contract

The host records version 1 with a random opaque reference, registered provider
and capability, unit, phase, safe disposition, configuration and authorization
observations, credential state, provider contact, attempt time and validity
window. Contact has explicit yes, no and unknown states. Only a typed verified
measurement can carry a count. A response that omits the measure stays
incomplete. A confirmed Settings change records the type of material change
and cannot carry verification of the Inbox count.

Protected owner checkpoints keep the exact connection/grant snapshot. The
owner history projection validates the finalized Conversation event, source
binding and current scope. Recovery references resolve only for the local
authenticated owner. They use the existing owner-only Settings authorization
and exact target and are consumed by a single maintenance and explicit
recheck. In-progress reads use the existing adapter and check cancellation
and authority again before each provider request and before publication.
Revoked or stale references cannot authorize use. An earlier finalized
receipt without diagnostic fields remains readable with the uncertainty
available at the time. Model and ordinary Desktop diagnostics expose
allowlisted observations and opaque references. Account routing identifiers
are returned only through the authenticated Settings navigation response.

## Decision trace

- [Decision 005](../decisions.md#decision-005--user-directed-effort-and-accountable-limits)
  retains the existing bounded Inbox read and receipt window. A new explicit
  owner action can justify a repeat. Authorization changes and cancellation
  fence delivery. A crashed or outstanding recheck cannot be activated again
  with the same receipt.
- [Decision 006](../decisions.md#decision-006--failure-categories-and-handling)
  distinguishes preflight authority, credential maintenance, provider
  contact, transport failures, and insufficient evidence. An inference or
  reply review failure remains a separate category.
- [Decision 007](../decisions.md#decision-007--tool-execution-and-study)
  preserves typed outcomes and the independent evidence left after a source
  is withdrawn. A provider response with no count remains an attempted check.
- [Decision 008](../decisions.md#decision-008--planner-study-and-execution)
  leaves measurement and effects to Execution. Study compares registered
  observations against still-open work. Planner chooses authorized next steps
  and the language of the response. Delivery rechecks the receipt.

## Running the controls

The daemon socket tests are in [test_owner_self_diagnosis.py](../../tests/test_owner_self_diagnosis.py)
and [test_owner_integration_diagnostic_replies.py](../../tests/test_owner_integration_diagnostic_replies.py).
Focused adapter controls are in [test_gmail_diagnostics.py](../../tests/test_gmail_diagnostics.py).
Use the real Desktop React fixture at `/test-fixtures/self-diagnose.html` with
`scenario=renewal&lang=en` and `scenario=grant&lang=es`. Inspect keyboard
focus and reload at 1280×900 and 760×600. The fixture uses a disposable
scripted daemon bridge. Socket tests provide independent evidence for actual
host dispatch and acknowledgements.

For authorized model-selected runs, use a signed-in Codex subscription
and disposable Gmail/OAuth data:

```sh
python -m alphonse.agent_v2.evaluation.dojo_gmail_inbox <new-journal.json> \
  --case renewal-incomplete --model <configured-model> --revision <candidate-revision>
python -m alphonse.agent_v2.evaluation.dojo_gmail_inbox <another-journal.json> \
  --case grant-recovery --model <configured-model> --revision <candidate-revision>
```

Attach the exact revision, resource counts, product entry points, and any
missing or failed evidence when recording reviews.
