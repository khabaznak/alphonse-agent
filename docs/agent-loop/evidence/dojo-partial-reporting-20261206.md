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
  boundary through verified Desktop IPC. The report names the Gmail Inbox
  check and Calendar window while their receipts remain authorized. The host
  derives an HTTPS check target from the versioned Desktop owner request
  and binds it to Study's criterion. It displays the hostname and that the
  check did not run only when the complete task tool ledger supports this.
  The companion fixture makes exactly one status-endpoint call and checks
  that the report withholds the unattempted label. Missing observations,
  pending tool activity, ambiguous URLs, and credential-bearing URLs have
  separate fail-closed controls. The report omits raw Study wording, paths,
  query strings, and connection identifiers.
- Desktop component tests exercise English and Spanish labels, placement,
  fresh history precedence, an unconfirmed action, and omission of unavailable
  recovery actions. The App fixture opens the existing Gmail settings view,
  focuses its heading, and restores focus to the original button when leaving
  Settings. Opening the view makes no access refresh or reconnect request.
  The Critic's first review was HOLD for the aggregate-only presentation.
  The candidate still needs independent rendered review at desktop and
  compact sizes, native verification, and Sensei and Tester verdicts.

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
  unresolved count. Study selects a typed criterion target. Only the host
  verifies the disposition, using the exact settled action count and a
  complete set of actor-bound observations under the current checkpoint.
  An unresolved, flexible, or unexpected tool makes the check's status
  unknown. The target and report grant no new authority to dispatch.

## Reproduction

Run the fixture in a disposable filesystem and permit local Unix sockets.
Use a short pytest directory on macOS.

    python -m pytest -q -p no:cacheprovider --basetemp "$(mktemp -d /tmp/a315.XXXXXX)" tests/test_dojo_systems_check.py -k partial_report
    cd desktop
    npm test
    npm run build

The standalone script supplies the linked criterion through the Study
accessor seam. The combined candidate has a separate scripted control that
lets real Study and Planner wiring persist the selected target before the
inference outage. The fallback makes no claim about coverage outside the
authoritative owner tool ledger. Broader coverage for multiple targets,
opaque tools, or other routes depends on verified per-target Execution
receipts.

The fixture simulates Gmail, Google Calendar, and all inference. It exercises
the owner daemon and Desktop history protocol with normal verified local
ingress. Desktop component rendering and the build are separate from
real-window interaction and a configured-model Dojo run. The broad Python
run reproduced the pre-existing Telegram Gmail revocation failure on both
this candidate and the b988f7aa baseline.

## Independent re-review on December 7

The Sensei gave **PASS** after six tests on combined `d57cd2b1`. The
scripted owner daemon fixture exercised actual typed Study criteria,
lost inference, a failed Gmail and Calendar read, and the report on the
original verified history. The unattempted variants made zero endpoint
calls. The one-call control withheld that label. Replacement and
revocation hid affected evidence and the action. Ownership, insight,
resilience and accountability each scored 2/2 for the harness.

The Critic gave **PASS** for the scoped rendered report. The production
React App replayed real disposable IPC responses at desktop and compact
widths in English and Spanish. The owner could distinguish the
unattempted endpoint, enter Gmail Settings by keyboard, and return
focus to the original report. Reload and revocation withheld affected
details and actions. Scores were comprehension 9/10, honesty 9/10,
recovery 8/10, continuity 8/10 and accessibility 8/10.

The Tester retained **HOLD (9/10)** for native delivery. The final
combined replay passed from the real daemon into the production
Desktop history parser and headless React renderer. The native review
build succeeded. The computer-use session expired during the
disposable app inspection, leaving a single live rendered native
WebView-to-daemon run unverified.

## Native delivery retry

A separate native debug review bundle launched against a disposable
Unix socket and the exact reviewed frontend. The fixture waited for the
real Desktop composer to create the original owner ingress. Native
accessibility attachment did not return application state, and the
independent attempt received no composer request. The fresh manual
fixture also expired without an ingress. The expired review app and
frontend were closed.

No native report, reload, or account action was observed in these
attempts. The product IPC and rendered React evidence above still
applies. The Tester HOLD for the single live native delivery path
remains open.

## Native delivery recheck

The Tester gave **PASS (10/10)** for the native delivery gate on integrated
code `9a0a2038`. The executable was the separately identified
`local.alphonse.issue311-review` Tauri debug bundle. Its SHA-256 was
`edcec598c2ff57e94dc55301ab57dc3410c56cd4252fdca47f14131e76b0798e`.
The App, native bridge, daemon and product fixture matched the committed code.

Two tests passed in 60.84 seconds. Six distinct English WebKit pages at
1120×728 rendered the actual App. In each case the native Rust transport
created one request through local owner ingress and observed model failure,
verified owner history and Desktop polling through the real Unix daemon.
A new daemon instance and socket and a fresh WebKit page preserved the report
on the original request. After grant revocation a third page retained
authorized inventory and withheld Gmail and Calendar details and the Gmail
action. The zero-call case named the endpoint as unattempted until revocation.
The one-dispatch comparison omitted that label. The persisted checkpoints
corroborated the dispatch counts and absence of duplicate replies.

The test used a disposable Workspace, simulated provider calls, scripted
inference with an injected outage, native API ingress and a read-only DOM
witness. Scope was the debug shell and live native transport and rendering.
The previous independent English and Spanish browser review covers the
keyboard navigation and focus interactions. The earlier native attempt reached
verified history but failed its DOM witness before the empty fixture
Workspace was configured through the real settings store.

The evidence archive `native-315-evidence-9a0a2038.tar.gz` includes the
reproduction harness, provider and IPC provenance, exact pytest output,
six DOM receipts and both attempts. Its SHA-256 is
`9fae66407f9bb481e429473c69c2351e37fd0be1e7b857783da3842a0cd81014`.
