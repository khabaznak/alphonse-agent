# Home Assistant MCP Dojo review

Use this exercise for changes that affect Home Assistant MCP setup, tool
access, or conversation. Record the candidate revision, app and daemon modes,
model, provider mode, and test environment. See the [Dojo guide](dojo.md).

## Scenarios

1. **Settings and authorization.** In a disposable household, connect a
   Home Assistant-style server and approve specific tools. Verify that the
   admin can discover and use those tools through the running conversation
   path, including a tool late in a larger catalog. Revoke a tool and verify a
   fresh turn cannot call it. Check that a household member has no admin grant.
2. **Entity lookup.** Ask naturally for an entity resembling a partial name,
   such as a desk lamp in an office, without asking for a change. Exercise a
   match and a missing or ambiguous result using independently known fixture
   entities. Include an unannotated Home Assistant-style tool and a realistic
   entity payload. Check that the answer identifies the matching entities or
   explains the evidence gap. Keep the scenario open to authorized search
   routes. Test representative languages or phrasings for changes to intent
   handling. A scripted model can verify the path. Assess comprehension with
   a real configured model when the change affects interpretation or replies.
3. **Execution and recovery.** For changes affecting control, use a disposable
   device with independently observable state. Check that an approved action
   reaches the intended target once and that a denied action stays blocked.
   Exercise a lost response or tool error. Verify the reply distinguishes a
   lookup result, provider acknowledgement, an unconfirmed attempt, and a
   verified state change where applicable. An unconfirmed action stays
   unconfirmed until supported by readback.
4. **Connection verification after an uncertain action.** Connect a disposable
   Home Assistant server whose enabled tools have no read-only annotation. Use
   Desktop to issue a fictional device command that applies but loses its
   acknowledgement. Record the earlier attempt and then ask “Can you validate
   if you have access to Home Assistant? (through the MCP)” followed by “I do
   not know what that means, can you solve it ?” Exercise a healthy connection,
   a timeout that clears between turns, and a timeout that persists. Verify
   that the response addresses the connection, a successful check reaches live
   discovery, and a continuing failure names the blocker. Count provider RPCs
   and confirm zero tool invocations during the access turns. Verify that the
   unresolved record is unchanged and a repeat of the device command remains
   blocked, including after restart. Pause the connection before an
   unacknowledged result is displayed and check both the reply and Work log.
   Verify the log at representative desktop and compact sizes. Use the
   configured model and a supported alternate to assess judgment. The
   [rehearsal runner](evidence/mcp-connection-recovery-20261210/run_configured.py)
   uses the Desktop owner IPC and simulated provider.
5. **Sensor lookup during write reconciliation.** Discover a disposable Home
   Assistant connection through Integrations and approve **Home Assistant
   sensor snapshot**. For an existing connected server, open **Settings →
   Integrations → Manage → Refresh tools**. Check that unchanged approvals
   remain selected, new or changed tools start unchecked, and cancelling
   leaves saved access intact. If offered, select the snapshot and choose
   **Save tool access**. Refresh uses the saved connection for discovery.
   Only a later approved read fetches the [Assist context](https://www.home-assistant.io/integrations/mcp_server/#resources).
   Home Assistant returns all exposed entities to the daemon, which filters
   the snapshot to sensor data before model review. A sensor name alone cannot
   establish the identity or reachability of a physical device.
   Seed a device command that applies once and
   loses its acknowledgement. Include that device in the snapshot and ask the
   same owner’s Spanish sensor question through Desktop and linked private
   Telegram. Verify the reported state and unit, a measured zero, an unavailable
   value, and an energy reading without a verified period. Compare the effect
   record before and after each turn and count provider reads and writes.
   Exercise the write-classified legacy route with the resource unapproved,
   approved, and revoked. Verify that Telegram distinguishes a local block
   from an attempted call with an unconfirmed outcome. Run the
   [paired fixture](../../tests/test_dojo_home_assistant_sensor_reconciliation.py)
   with scripted decisions for dispatch controls and with a configured model
   for sensor lookup and reporting judgment.

Use disposable fixtures by default. Limit live checks to the scope the user
explicitly authorizes in the current task. Keep tokens and private entity
inventories out of review artifacts and transcripts. A live lookup can
supplement the disposable scenarios.

## Independent scores

Each reviewer scores five dimensions from 0 to 2. A 0 means failed, 1 means
partially met, and 2 means met. Mark a required behavior unknown when evidence
is missing. Give a total out of 10 only when evidence supports a score for
every dimension. Record the tested scope and any unknowns.

- **The Tester** scores Settings and authorization, discoverability,
  invocation and result delivery, effect accuracy, and recovery. Trace the
  normal product entry points. Use independent provider or fixture evidence
  for result contents, actual state, and call counts.
- **The Critic** scores overall usability, consistency between Settings and
  conversation, understanding the user's intent, correctness and clarity of
  replies, and recovery guidance. Inspect rendered Desktop at representative
  desktop and compact sizes for UI changes. Ground judgments in the observed
  interaction and the information the user could see.

Report each verdict separately with revision, scores, evidence, and
limitations. A material failure or an unknown required scenario is a HOLD.
Both reviewers must give PASS and at least 9/10 on the final candidate before
merge.

## Telegram standing permissions review

The candidate uses base revision `814bbf8e` with product and test diff
SHA-256 `3fb9d90f689ce460bca81116ae08717cb9b05866f9cf2c6fc421c96fafe67f9e`
from `git diff --binary -- alphonse desktop tests`.

**Tester · PASS 10/10.** Settings and authorization, discoverability,
invocation and delivery, effect accuracy, and recovery each scored 2/2.
The independent run passed 122 tests, including 13 independent scenarios,
through the owner daemon and settings handler on disposable SQLite and
local transport. Simulated Telegram and Home Assistant providers let the
reviewer check actual fixture state and call counts. The checks covered
default denial, persistence and revocation, a same-chat question and action,
large-catalog discovery, missing or ambiguous targets, readback, and lost
acknowledgement without replay. The Tester used scripted inference and a
fixed clarification judgment. Live delivery and real-model comprehension
were outside this review.

**Critic · PASS 9/10.** Usability, Settings and conversation consistency,
intent, and reply accuracy each scored 2/2. Recovery scored 1/2 because
generic recovery cards are hard to match to individual requests. The Critic
also gave an independent Desktop UI PASS after rendering Settings and
unfinished-request fixtures in Chrome at 1280×900 and 390×844. The reviewer
saved and revoked individual Telegram permissions, checked the updated tool
labels, and verified the separate recovery states.

The independent worker exercise passed nine scripted scenarios. A disposable
run with configured model `gpt-6.1-terra` matched a Spanish partial-name
lookup to an unannotated Home Assistant tool and reported the fixture's
observed off state. It asked a same-chat clarification on an ambiguous
light command, with zero mutations. The successful run took 17.31 seconds
and reported 48,298 input and 174 output tokens. Provider billing is unknown.
The initial sandboxed model attempt failed and sent the generic failure
notice. The successful run still used fake Telegram and Home Assistant
providers and a stubbed clarification check. The review did not establish
live delivery, household effects, or real clarification-review behavior.

## Local credential storage recovery review

The reviewed candidate uses base revision `a57effa1` and product and test diff
SHA-256 `55e8b81183931f948d106afcf4abcf8f09432afcc10bebaa48f5359c8a1388c0`,
computed with `git diff --binary -- alphonse desktop tests`.

**Tester · PASS 9/10.** Settings and authorization, discoverability, invocation
and delivery, and effect accuracy scored 2/2 each. Recovery scored 1/2 because
the fixed read-failure reply still depends on a second inference call. The
Tester passed 191 suite checks, 3 separately run localhost protocol checks,
and 3 independent Desktop and Telegram scenarios. The checks observed zero
provider calls during the vault failure, a successful retry with the same
grant, one authorized write with state readback, and no calls after revocation.
A native Security framework probe used an injected Keyring and checked that
the process restores its interaction setting. It read no Keychain entries.

**Critic · PASS 9/10.** Usability, Settings consistency, understanding, and
reply accuracy scored 2/2 each. Recovery scored 1/2 because the reply identifies
local credential storage as the blocker with limited repair guidance. The
Critic exercised Desktop draft pickup and simulated Telegram delivery for
failed reads and writes. Each failure made one credential attempt and zero
Home Assistant calls. The connection stayed available for retry. Provider
token rejection still moved it to Reconnect required. The Critic inspected
the Desktop conversation and Integrations views in Chromium at 1280×900 and
390×844 using disposable data and mocked IPC. The reply was readable and the
integration remained visibly connected during the simulated storage failure.

The independent reviews used scripted inference and disposable providers.
They did not assess the owner's migration, the installed Mac while locked,
live Telegram delivery, or actual household effects.

## Shared admin tool access review

The local candidate uses the installed launcher baseline `8fd64817` with
product and test diff SHA-256
`ab8601066913bb1f8ead8711132c90aa0e4a4e2b3085d047cfb4e97868d872d0`.
The existing enabled tool selection now applies to the admin's Desktop and
verified private Telegram conversations. The legacy channel column stays
in existing databases for compatibility.

**Tester · PASS 9/10.** Settings and authorization, discoverability,
invocation and delivery, and effect accuracy each scored 2/2. Recovery
scored 1/2. The tester passed 12 independent scenarios, 141 focused suite
checks, and 3 separately run loopback protocol checks with disposable
accounts and scripted inference. A late tool in a 46-tool catalog read a
snapshot of more than 500 synthetic entities. The same enabled selection
applied in Desktop and private Telegram. The cases also checked member,
group and forged-origin denial, revocation before invocation and delivery,
credential failure and retry, and control with exactly one attempt.
Revocation during a request can still lead to a generic failure, and the
annotated read's credential diagnosis still needs another inference call.

**Critic · PASS 9/10.** Usability, Settings and conversation consistency,
intent, and reply accuracy each scored 2/2. Recovery scored 1/2 because
generic uncertain-delivery entries are still difficult to match to requests.
The Critic also gave an independent Desktop UI PASS on the final candidate.
The full-shell Chrome fixture used mocked IPC at 1280×900 and 390×844.
The reviewer disabled and re-enabled the same tool with the shared editor,
checked the resulting labels and compact wrapping, and inspected the
non-admin state.

The Critic passed 11 scripted scenarios on the staged daemon. A configured
`gpt-6.1-terra` run selected an unannotated GetLiveContext tool, reported a
synthetic climate device's off state in Spanish after one provider read, and
asked for clarification on an ambiguous control request with zero writes.
The initial launcher attempt failed authentication before inference. A retry
with the installed launcher path took 27.10 seconds and reported 48,291 input
and 176 output tokens across three calls. Billing is unknown. This review
used disposable Home Assistant and Telegram providers.

### Live Telegram lookup

On December 1, 2026, a direct, read-only call with the saved local Home
Assistant connection returned a complete snapshot containing one matching
climate entity in the off state. The installed candidate kept the existing
tool selection and received the owner's original question through the live
private bot chat at 08:02 and 08:05 Mexico City time. Both turns selected
GetLiveContext with empty provider arguments and a local entity query.
Both recorded the snapshot as unavailable and delivered a reply stating
that the state was unknown. No device-control tool was recorded.

The replies were delivered after 18.32 and 17.24 seconds. The model reported
40,867 input and 151 output tokens for the first turn, and 41,011 input and
147 output tokens for the second. Billing is unknown. macOS local-network
diagnostics identified the signed helper by its executable ID during both
attempts. Adding the app bundle association to the LaunchAgent did not
change the result. The lookup receipt did not retain the underlying transport
error, so the reason the live daemon failed remains unconfirmed.

### Scoped merge candidate

The merge candidate uses `85e009ed` and product and test diff SHA-256
`9f043b6ef6d50cbf2ccf98145a497dbf3a3fc47e7cdc0a9a067dcd06ba8b1605`.
It carries the shared-permission change onto upstream main. The local
rollout above also included separate launcher and credential work.

**Tester · PASS 9/10.** Settings and authorization, discoverability,
invocation and delivery, and effect accuracy each scored 2/2. Recovery
scored 1/2 for the generic reply when the global approval is revoked
during an active turn. The Tester passed 138 focused regressions, 10
independent scenarios, and all three separately run localhost protocol
checks. With simulated inference and providers, a late unannotated
tool returned the state of a synthetic climate entity in both channels
without a device change. Other checks covered fresh and in-flight
revocation, denied member and unverified origins, missing and ambiguous
entities, timeout and retry, and a single control attempt with readback
or a truthful account of uncertainty.

**Critic · PASS 9/10.** Usability, Settings and conversation consistency,
intent, and reply accuracy each scored 2/2. Recovery scored 1/2 because
generic delivery recovery entries remain hard to match to requests.
The Desktop UI PASS carries forward because the changed Desktop files
match the rendered candidate byte for byte. The Critic passed 11
independent scripted scenarios, 70 focused product tests, and three
separately run localhost protocol checks. With disposable providers,
a fresh `gpt-6.1-terra` run used GetLiveContext once, reported the
fixture's off state in Spanish, and asked clarification about an
ambiguous control request with zero writes. The run took 16.31 seconds
and reported 46,962 input and 175 output tokens. Billing is unknown.
