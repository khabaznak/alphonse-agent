# On-demand Gmail Inbox renewal

An authorized Desktop Inbox request can refresh the existing credential and
continue on the same turn. The host checks the exact account and Inbox grant,
exchanges only the already-consented scopes, persists the new generation,
and revalidates the original authority before the one label read. The
count-only and Inbox-content grant routes use the same credential operation.
A refresh receipt and a provider verification receipt make separate claims.

The OAuth lease remains the cross-process write fence. Requests on the same
daemon share a single active renewal per connection. A known transient failure
keeps the connection in place. A rejected refresh grant can surface Reconnect.
For an unconfirmed exchange or failed persistence, retain the existing lease
fence to avoid replaying a possibly consumed credential. An explicit account
reconnect can reconcile that case. Recovery remains constrained to the
existing Google client. External clients in Google's Testing publishing state
can have seven-day refresh tokens. This change leaves that configuration up to
the owner.

- [Decision 005](../decisions.md#decision-005--user-directed-effort-and-accountable-limits)
  permits one on-demand renewal in scope, with bounded waiting and one Inbox read.
- [Decision 006](../decisions.md#decision-006--failure-categories-and-handling)
  distinguishes a temporary renewal failure, rejected consent, uncertain
  exchange, and a provider response that cannot verify the count.
- [Decision 007](../decisions.md#decision-007--tool-execution-and-study)
  keeps the maintenance and provider observations separate. A stop prevents
  mailbox reads and delivery. If Google has already returned a rotation, the
  host can persist it to reconcile that exchange while the grant still holds.
  A revoked grant or uncertain persistence fences future use.
- [Decision 008](../decisions.md#decision-008--planner-study-and-execution)
  puts credential work inside the trusted executor. Study receives the
  allowlisted facts and Planner addresses any remaining gap. The model can
  neither request OAuth scopes nor obtain a token.

Run the [scripted controls](../../tests/test_gmail_automatic_renewal.py) using
the local Desktop socket and disposable provider. The [Gmail Dojo runner](../../alphonse/agent_v2/evaluation/dojo_gmail_inbox.py)
also accepts `automatic-zero` and `automatic-incomplete` for real model
selection over fake OAuth and Gmail. The expected outcomes are one successful
refresh and one Inbox read, with zero verified in the first case and the count
left unverified in the second. The paired Desktop fixture scenarios can be
opened at `/test-fixtures/self-diagnose.html?scenario=automatic-zero&lang=en`
and `/test-fixtures/self-diagnose.html?scenario=automatic-incomplete&lang=es`.
