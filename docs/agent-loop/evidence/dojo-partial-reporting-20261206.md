# Dojo evidence for durable partial findings

Issue #315 tests a disposable Desktop owner systems check. The owner asks
Alphonse to establish enabled integration scope and investigate operational
health. The fixture records the local configuration, a Gmail access-renewal
blocker, and a busy Google Calendar credential. The status endpoint remains
unchecked when inference stops. A second control revokes the Gmail grant and
replaces it before the report is published.

## Observed outcomes

- Verified Desktop ingress, status, and Conversation history use local IPC and
  a temporary SQLite database. The report attaches to the original user
  message and survives a daemon restart. The history call without the verified
  owner option does not carry the report.
- The report retains the enabled configuration and the observed provider
  blockers. It describes recorded checks as open or unverified and does not
  claim health for any configured source. The status endpoint receives no
  call. The fixture records one Calendar read attempt and five scripted
  inference calls, including the injected outage. There is no final inference
  call, duplicate response, or live provider spend.
- A replacement grant does not inherit the previous Gmail outcome or its
  recovery action. Revoking Calendar and Gmail removes their affected detail
  from fresh history and leaves the unaffected inventory. Private identifiers
  and diagnostics do not appear in the report.
- The standalone linked-criteria control exercises the Study accessor
  boundary through verified Desktop IPC. The report names the Gmail Inbox check
  and the Calendar window when cited receipts remain authorized. Revocation
  removes the affected labels. It keeps an aggregate for criteria without a
  currently accessible source and omits arbitrary Study text.
- Desktop component tests exercise English and Spanish labels, placement,
  fresh history precedence, an unconfirmed action, and omission of unavailable
  recovery actions. The Critic's first review was HOLD for the aggregate-only
  presentation. The source-linked revision still needs independent rendered,
  keyboard, and native review, as well as Sensei and Tester verdicts.

## Decision trace

- **005.** A failure can prevent further model work while leaving usable
  evidence. Publication consumes neither a new action nor a model reservation.
  The fallback keeps the observed interruption and reports what remains open.
- **006.** The simulated inference service outage interrupts report writing.
  Gmail and Calendar separately provide tool outcomes. The saved report
  identifies available facts and the Integrations route while the affected
  Gmail grant remains current.
- **007.** A source-bound receipt records the provider check. Settled read
  evidence supports the visible claims. A pending or uncertain action preserves
  uncertainty, and the report offers no automatic retry. Claim and
  cancellation checks govern publication. Source grants are checked again
  when projecting live status or history.
- **008.** The report consumes the existing checkpoint and Study criteria.
  It neither selects another action nor runs Execution. Legacy checklist
  wording has no criterion-level provenance, so the report uses an aggregate
  unresolved count. Named checks describe the cited source, grounded in current
  receipt authority. They do not establish whether further work was attempted.

## Reproduction

Run the fixture in a disposable filesystem and permit local Unix sockets.
Use a short pytest directory on macOS.

    python -m pytest -q -p no:cacheprovider --basetemp "$(mktemp -d /tmp/a315.XXXXXX)" tests/test_dojo_systems_check.py -k partial_report
    cd desktop
    npm test
    npm run build

The fixture confirms zero status-endpoint calls. A checklist or criterion
without a receipt cannot establish an unattempted action in product. The
endpoint receives no named criterion in the report. A useful label would
require Study to bind that criterion to a typed, owner-visible target in
authorized settings or the request. Explicit attempt status also needs a
checkpointed target and a per-target dispatch or pre-dispatch disposition.
This remains open for the combined review.

The fixture simulates Gmail, Google Calendar, and all inference. It exercises
the owner daemon and Desktop history protocol with normal verified local
ingress. Desktop component rendering and the build are separate from
real-window interaction and a configured-model Dojo run. The broad Python
run reproduced the pre-existing Telegram Gmail revocation failure on both
this candidate and the b988f7aa baseline.
