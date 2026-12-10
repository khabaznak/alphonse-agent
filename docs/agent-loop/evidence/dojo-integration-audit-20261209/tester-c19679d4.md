# Integration audit Dojo — The Tester

**PASS · 10/10** for product revision `c19679d4046450b3150fa2baf2ad3f21934d676e`.

Independent validation ran 19 focused tests in 17.31 seconds. The suite covered all seven audit Dojo scenarios, per-connection report checks, the legacy settings-only inventory, scoped read failures, and the existing MCP owner authorization lifecycle. I also observed three independent delivery races using the normal Desktop owner Unix socket. The fixtures used scripted inference, disposable SQLite data, and simulated Gmail, Calendar, OAuth, and MCP providers. The production-scale control used 2,600 conversation events and 320 historical checkpoints with about 50 MiB of synthetic state. No real accounts or devices were contacted, and these checks incurred no inference charges. Client acknowledgement verifies persistence at the Desktop protocol boundary. Installed Desktop rendering and model-selected behavior are outside this review.

## Scores

- **Settings and authorization · 2/2.** The report included the enabled owner scope. Foreign and disabled canaries remained hidden. Gmail grant withdrawal before pickup withheld its result while preserving Calendar. Withdrawing an approved MCP read at provider return excluded its protected payload and left the MCP connection yellow. Actual Gmail revocation after pickup kept acknowledgement unconfirmed, withheld Gmail, and left no saved report.
- **Discoverability · 2/2.** The real owner loop offered inventory and scoped probe descriptors. MCP read discovery used a fixture server with an enabled read in its Settings grant. After a clock check and deletion of incidental history, inventory still reached dispatch and settlement. In the same-name test, two connections remained distinct and only the exact authorized Gmail connection was green.
- **Invocation and delivery · 2/2.** Each of seven scripted controls yielded one acknowledged answer persisted verbatim for the same turn. A duplicate acknowledgement was idempotent, a second pickup returned no answer, and the outbound history contained one report. An unrelated connection added after pickup left the exact delivered three-row report intact.
- **Effect accuracy · 2/2.** The mixed provider journal recorded one Calendar service-disabled response and one verified Gmail Inbox read. The report gave Calendar red, Gmail green, and the connection with unverified sensors yellow. The four-row MCP timeout run independently observed one call per read adapter and all four rows. The synthetic credentials remained unchanged, and the tests found no protected provider contents or secret canaries in the report.
- **Recovery · 2/2.** The four-row audit preserved Gmail's verified result after the MCP timeout, with the MCP row yellow. The action-limit control preserved all three rows and reported the limit after one Calendar check and zero Gmail calls. Scope removal and addition before pickup kept the surviving verified findings and marked the new connection unverified.

## Regressions fixed and verified

- On revision `51d72055`, adding a connection between pickup and acknowledgement rejected an already-returned report and left it out of Conversation. The final candidate accepted acknowledgement without rewriting the three-row pickup. A real source revocation still blocked persistence.
- On revision `99b75e33`, one approved MCP read timeout blocked Desktop draft pickup after a completed mixed audit. The final candidate delivered four rows, including the scoped MCP failure and the independently verified Gmail result.

## Evidence

The exact-revision scripted journals are [scripted-controls.json](scripted-controls.json). The mixed run took 1.076 seconds and the MCP timeout run took 1.583 seconds. Independent pytest output is in [tester-pytest.txt](tester-pytest.txt). The duplicate acknowledgement, real grant revocation after pickup, and MCP grant revocation at provider return are in [tester-delivery-controls.json](tester-delivery-controls.json).
