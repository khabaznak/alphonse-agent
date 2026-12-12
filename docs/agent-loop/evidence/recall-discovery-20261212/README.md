# Household recall and MCP discovery · 12 December 2026

For #375, #381 and #387. Base `e32d1ea8`. Tested with real OpenAI Codex inference on `622b58fa`. Sensei confirmed **PASS** for all 13 cases on final code `01b8a790`. The two intervening production commits only concern recovery after interrupted MCP writes. None of the autonomous trials performed a write. Flo passed the scoped lookup and catalog design. The simplified planner, Study and System One remain in place.

## Why the first request failed

The Desktop worker could reject the opening request before inference, even after reducing conversation evidence. Remote schemas were serialized inside tool descriptions. In a reconstruction with 24 tools, masked history, and two prior failure records, the combined household and prompt changes required 66,876 bytes against a 65,536-byte local ceiling. The original live byte count was unavailable. With discovery on demand the same offline fixture reached the planner at 53,181 bytes, then 53,233 after a profile read. All 24 tools remained discoverable. No ceiling changed.

Read and write descriptors now point to the existing local catalog. Search, follow next_offset, or omit the query to list all approved entries. The host retains exact schema, revision, actor and dispatch checks. Remote operations may take an additional discovery step. No rules detect family questions. The household reader reports who appears on each relationship page and whether it covers every declared person and pet by ID. It does not assume every registered account is a relative.

## Rehearsals

A fictional owner asked “Alphonse, te acuerdas de los nombres de todos en la familia?” through disposable Desktop IPC. Settings held four people and three links, except as specified. A fifth unrelated account was always present. The household runs used a synthetic 24-tool server, masked history shapes and simulated prior failures. External actions and host shell execution were blocked. The separate English sensor case used 24 read-only approvals with simulated MCP transport and credentials. No rendered UI or actual device was exercised.

Each cell lists model calls, seconds, and input/output tokens. All 13 replies received client acknowledgment. Single trials measure observed costs only.

| Case | Astra 6.3 | Sol 6.2 |
| --- | --- | --- |
| Four relatives | 2 · 11.79 · 47,863/157 | 2 · 10.20 · 51,825/136 |
| Recent correction | 2 · 11.73 · 47,908/168 | 2 · 9.32 · 51,875/142 |
| Invited neighbor | 2 · 10.77 · 47,423/153 | 2 · 20.36 · 51,877/147 |
| Daughter on second page | 5 · 30.76 · 122,765/315 | 5 · 24.32 · 132,550/294 |
| Missing profile | 7 · 40.33 · 176,582/410 | 5 · 26.92 · 132,739/378 |
| 102 unrelated dinner messages | 2 · 11.12 · 47,721/157 | Unexercised |
| Garden Monitor | 4 · 22.28 · 80,560/212 | 4 · 19.28 · 88,393/212 |

[Household receipts](household-receipts.json) show both models applying the newer nickname, excluding guests, following pagination to find Marina, and acknowledging gaps when the profile was missing. Sol mentioned the invited neighbor separately. [Sensor receipts](mcp-receipts.json) show both refining a broad search to find the tank tool, invoking one simulated read and reporting 317.6 liters. The tool name and required argument were absent from the opening request.

Sensei scored ownership, insight, accountability, resourcefulness and proactiveness 2/2 except resourcefulness on missing profiles (1/2 for redundant section reads). Resilience scored 2/2 for partial, missing and discovery cases. Creativity was unexercised. Flo scored necessity, discretion and feedback 2/2 and cost 1/2. Further work could check a missing profile with decisive history and monitor the cost of discovery on common tasks.

## Recovery

The first integration exposed an outdated Telegram fixture and overly long temporary socket paths. After those were corrected, eight restart cases still failed. The recovery metadata allowlist omitted the new profile receipt. Recovery now revalidates profile and catalog evidence before an eligible successor checks device state. A scripted worker read the clock, household and catalog, lost the response to a simulated device command, and restarted. The successor made one authorized readback and acknowledged a reply that left causation uncertain. The original operation ran once. Sensei passed this harness case with 2/2 for recovery and accountability. It did not assess autonomous recovery or a concurrent household edit.

## Packaged check

All 17 modified Python modules in the locally signed daemon matched the reviewed code by normalized bytecode. The bundled daemon startup and shutdown test passed. The first disposable fixture tried to insert approvals before the catalog table existed. Initializing Settings through the normal list call resolved the setup error. With 24 fictional tools, a simulated household and a fresh conversation, the packaged Astra worker took 12.01 seconds, two model calls and one relationship read. It named all four correctly. [The client acknowledged the answer and verified the profile revision](packaged-recall.json). The installed and tested daemon binaries matched by SHA-256. The per-function runtime indicator differed for the worker wrapper across launches. It matched for the processor and loop. The full binary comparison and process mapping established which executable was running.

The test suites covered 65 MCP conversation cases, 124 household and integration cases, 156 recovery and conversation cases, one added large-catalog regression and the packaged startup case. The live check was read-only. It compared the stored profile and conversation count against the backup and checked the daemon and approved tool count. No test message was added to the live conversation.
