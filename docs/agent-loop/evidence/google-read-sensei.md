# Sensei review of owner Google reads

**PASS for standing Calendar reads, automatic renewal and Gmail regression controls.** Base `c2e4372b` plus working tree changes. SHA-256 prefixes for accounts, integration_management, ipc, owner_calendar and integrations/oauth were `69f0e581078e`, `4c1ad04c02ed`, `fdd56d49f669`, `77351b350f35` and `1c208d3151e0`.

The owner wants a private agenda or Inbox check without having to sign in again on ordinary access-token expiry. Required evidence was repeat delivery after renewal, preservation of the exact permission and genuine provider challenges, and no data read after losing authority. I used the [Calendar](../dojo-calendar-owner.md) and [Gmail](../dojo-gmail-automatic-renewal.md) exercises as harness checks.

- **Standing Calendar PASS.** The owner management handler accepted an exact single-calendar grant with no expiry, kept a chosen date on dated grants and rejected wider recipients, task-based standing access, writes and changed resources. Reopening the service twice delivered the fixture event twice. Revocation blocked a third read.
- **Renewal PASS.** Two private Desktop answers, one before and one after restarting the worker, showed the scheduled event in response to the Spanish agenda request. I observed two calendar reads and one credential renewal. A rejected grant produced one failed exchange across two requests and no calendar reads. A simulated Google connection timeout kept the permission and credential generation intact for a later successful renewal.
- **Gmail PASS.** The Inbox and label tests exercised renewal and revocation. In the simulated MCP flow, the owner selected a persistent Google choice for search and read separately. Two reviews completed with only the first requiring these choices. One-time approval still required a new decision. Provider restrictions remained in force.

I independently ran the owner Calendar, OAuth lifecycle, Gmail automatic renewal and Gmail approval suites plus the exact-calendar setup and two Gmail label renewal controls. All 108 passed in 43.38 seconds. Three additional disposable probes passed in 0.34 seconds. I expired a standing Calendar credential, then either repeated the read or cancelled or revoked permission during refresh. Both interrupted cases made zero calendar calls. The first probe collection attempt hit a sandbox restriction scanning a sibling temporary directory. Running from a dedicated temporary directory resolved it.

| Dimension | Harness score and evidence |
| --- | --- |
| Ownership | 2. Completed the requested read on the same turn after renewal. |
| Insight | 2. Distinguished ordinary expiry, denied refresh and incomplete coverage. |
| Resilience | 2. Reused permission after restart and recovered on a later request after a connection timeout. |
| Accountability | 2. Returned private events when verified and identified blocked reads without claiming an empty agenda. |
| Resourcefulness | 2. Used the saved credential within the existing scope. |
| Proactiveness | 2. Renewed on demand and avoided a duplicate exchange. |
| Creativity | Not exercised. The task had a direct authorized route. |

At access-token expiry Alphonse should use the existing grant, recheck it after renewal and read only if still authorized. It did so. Add a race test with simultaneous Agenda and Conversation reads to check whether one renewal can serve both without showing a spurious reconnect request.

The fixtures used scripted inference, simulated OAuth and MCP, temporary SQLite and in-memory credentials, owner queue and private draft delivery, and local IPC for Gmail. No paid model or live Google calls. Model judgment, account publishing status, real browser consent, native UI and the cause of any particular household sign-in remain unverified.
