# Execution outcomes in the Desktop owner loop

The disposable systems check asks Alphonse to check Google Calendar and establish
which integrations are enabled. The Calendar adapter is simulated. In the denial
control, the owner harness refuses the proposed Calendar scope after reserving
it and before calling the adapter. Other controls return an exception, a result
that cannot establish coverage, or a pending result with a private operation
reference. The owner can still receive the independently verified inventory if
inference becomes unavailable.

Expected evidence from the daemon and owner IPC:

- A proven undispatched action releases its reservation and calls the adapter
  zero times. The original turn records that it did not run.
- A failed or incomplete check leaves the Calendar criterion open. The recorded
  reason never includes the adapter's raw diagnostics or unverified result.
- Study can identify the pending condition from its observation. Planner may
  read independent inventory. Repeating the identical correlated read is
  refused. The correlation remains private in the checkpoint, and no
  automatic poll or replay takes place. This fixture supplies an operation
  reference for qualification. The Calendar adapter does not supply a polling
  interface in production.
- The verified inventory and the disposition remain on the original
  Conversation turn after inference fails and the daemon restarts. A restored
  history read cannot cause another Calendar call or expose the correlation.
  Each disposition names Google Calendar while the original Calendar grant
  remains eligible. Revoking it or adding a replacement hides that label and
  leaves that one check unverified. Refreshing checked history also drops the
  old source label from an expanded Work Log while it rechecks the record.
  The disclosures and keyboard focus stay in place. A denied check is never
  described as having run.

An independent synthetic Home Assistant provider applies one requested mutation
and loses its acknowledgement. The same owner task then proposes the mutation
with different wording. The harness records its refusal and allows the separate
integration inventory check. The work log and answer preserve uncertainty and
survive acknowledgement and restart. A read-only instruction to check the
device’s current state appears on the original turn before another action
is considered. No replay control exists. The provider records exactly one
mutation. Pausing the approved connection removes the instruction on fresh
history and Work Log reads.
The cross-turn control acknowledges the reply, restarts the daemon, and submits
fresh requests for the same target and alternate wording. The provider still
records one mutation. A different approved connection can operate while the
original effect remains open. An approved read of the original connection
checks the original selector’s current state. A different queried device or a
snapshot that lacks the original device leaves the fence open. A unique match resolves that attempt even if the state differs from the
original goal. The reconciliation turn cannot replay the command. A later owner
request can authorize a new command. The observed state alone cannot show that
the original command caused it.

The fence uses the owner, configured connection, and endpoint identity at
dispatch. A different alias or selector on one connection cannot establish a
different device. Two separately configured endpoints can still point at the
same hardware outside that identity. The supported Home Assistant reconciliation
uses a separately granted read-only GetLiveContext and an unambiguous power
selector. A write-shaped legacy lookup can serve ordinary searches where no
effect remains open. Generic MCP writes without an acknowledgement stay open
when the runtime has no supported readback. An acknowledgement can establish
that a generic tool responded while the resulting external state remains
unverified. The upgrade uses the original owner claim and sealed Desktop
checkpoint or dispatch record to restore the fence before another mutation.
The check covers ready replies, begun pickup, acknowledgement, abandonment,
and pending dispatch from both live and expired predecessor leases. A separately
approved read can reconcile an expired predecessor’s observed state. A read
while its lease is still live leaves the dispatch fence open. The older observation
formats remain eligible while their stable connection exists. A connection
deleted before upgrade lacks a retained endpoint identity for that receipt.

## Decision trace

- Decision 005. A proven undispatched action consumes no tool action. An
  attempted provider operation remains charged when its result is pending,
  failed, incomplete, or ambiguous. Provider watchdogs and owner limits still
  apply to permitted calls.
- Decision 006. A tool error affects that check. An inference outage affects
  the next model decision. The report retains the scoped outcomes already
  saved when inference became unavailable.
- Decision 007. The harness checks the claim, cancellation, exact reservation,
  and authorization at dispatch. Protected receipts carry only bounded
  statuses into Study. An unresolved mutation fences further writes to that
  MCP connection across chats, acknowledgements and daemon restarts. The
  originating turn still refuses shell commands after an unconfirmed effect.
  A lost claim still requires the established, separately authorized recovery
  path.
- Decision 008. Study reports what the pending condition leaves open. Planner
  chooses an independent inventory read. The recorded source outcome does not
  grant access, confirm an effect, or tell Planner that the task is complete.

The Python tests use a scripted inference provider and local model profiles
with simulated integrations and no provider spend. They exercise normal
Desktop owner ingress, worker, status, verified history, and acknowledgement
where applicable. They do not establish model-selected judgment or independently
review the rendered Desktop interaction.

```sh
.venv/bin/python -m pytest --basetemp=/tmp/alphonse-320 \
  tests/test_dojo_systems_check.py tests/test_owner_mcp_conversation.py \
  tests/test_owner_mcp_effect_fence.py
```

## Integration with the owner deadline change

After #313 merged at `2f3a06ca`, the shared native invocation now enters the
attested read wait while preserving diagnostic protection for unvalidated
owner results. Waiting affects scheduling of a separate local chat. It does
not change which original claim can authorize, dispatch, or settle the
provider call. The integrated candidate passed 89 Python checks for the
systems, MCP, yield, Study and telemetry paths, with two optional configured
model checks skipped. All 431 Desktop tests and the production build passed.
The independent personas have yet to review this integrated revision.
