# Home Assistant sensor lookups during write reconciliation

The December 12, 2026 Dojo exercised candidate `7353a410` for
[issue #368](https://github.com/khabaznak/alphonse-agent/issues/368).
It used the daemon’s Desktop Unix IPC pickup and acknowledgement path and the
same owner’s linked private Telegram listener, delivery ledger, and send path.
Home Assistant and Telegram were disposable fixtures. Desktop evidence came
from the reply delivered to the IPC client. The run used no household devices,
sensor values, credentials, or Telegram messages.

The fixture used an approved device command that applied once and lost its
acknowledgement. The Home Assistant snapshot included the old write target,
a power sensor, and a cumulative energy sensor. The approval applied to the
fixed Assist snapshot resource on that connection. Both channels received the
same Spanish prompts. The harness compared the complete original effect row
before and after each follow-up.

| Scenario | Verified result |
| --- | --- |
| Current power | Both channels reported 125 W of instantaneous power. |
| Measured zero | Both channels reported 0 W as the current reading. |
| Unavailable state | Both channels reported that the current power reading was unavailable. |
| Cumulative energy | Both channels reported 14.2 kWh with daily production unverified. |
| Unapproved snapshot and fenced legacy lookup | Telegram explained the local block and gave a direct check and an Integrations option in Spanish. No provider RPC ran. |
| Fenced legacy lookup with an approved snapshot | Telegram retried with the approved resource. The legacy proposal sent no provider RPC. |
| Grant revoked during initial or recovery planning | Telegram explained the permission block and what remained unverified in Spanish. No provider RPC ran. |
| Attempted write with an unknown outcome | The fixture applied the device command once. Telegram said it attempted the request and could not confirm the result. |

Each approved lookup made one `resources/read` and zero device writes. The
original write stayed unresolved. The resource receives only its fixed URI.
The owner’s search term is used locally, and only sensor fields are retained
as evidence for this capability. The original device state in the provider
snapshot did not become reconciliation evidence.

The Home Assistant 2026.12 resource contract was checked against the provider
documentation and source. The fixture exercised legacy initialization and
the new path was separately checked against modern discovery metadata and
the required resource request header. Existing connections must rediscover
capabilities before the new choice appears in the tool access list. Desktop
exposes OAuth rediscovery when a saved connection reaches the reconnect state.
[Home Assistant resource documentation](https://www.home-assistant.io/integrations/mcp_server/#resources), [Home Assistant resource handler](https://github.com/home-assistant/core/blob/2026.12.0/homeassistant/components/mcp_server/server.py), [MCP resource transport](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http#standard-request-headers)

The [paired fixture](../../../../tests/test_dojo_home_assistant_sensor_reconciliation.py)
uses scripted decisions for dispatch and revocation controls. Set
`ALPHONSE_HA_DOJO_MODEL` and `ALPHONSE_V2_CODEX_CLI_BIN` to exercise the eight
paired sensor turns with a configured Planner, and set `ALPHONSE_HA_DOJO_OUTPUT`
to save the replies, model decisions and usage, provider traces, and effect
rows. Use a short pytest base temp path on macOS for Unix socket paths.

| Run | Turns | Configured model calls | Input tokens | Output tokens | Model time |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Scripted](scripted.json) | 13 | 0 | | | |
| [gpt-6.1-terra](terra.json) | 13 | 16 | 277,314 | 1,195 | 74.55 s |
| [gpt-6.1-sol](sol.json) | 13 | 16 | 278,464 | 1,202 | 84.29 s |

Both configured runs passed. The targeted MCP, owner conversation,
reconciliation, Telegram delivery, and loop suite passed 200 checks and
skipped the opt-in configured case in its default invocation. The first Sol
run exposed a test that rejected any mention of 0 W in an unavailable reply.
The reply explicitly said the reading and zero were unverified. The rerun
retained the model replies for independent review and passed the corrected
check.

## Independent review

**Flo — PASS, 8/8.** The explicit owner and connection grant was necessary and
the Planner could choose the documented snapshot. After the legacy proposal
was fenced, the authorized read remained available on the same connection.
The paired turns used one resource read each, and the full unresolved effect
row stayed identical. The main owner-loop and paired fixture check passed
independently with 74 tests and one configured case skipped.

**Critic — PASS, 9/10.** Both channels made the measured and unavailable
outcomes clear. The two Spanish failure messages distinguished a local block
from an attempted call with an unknown outcome. Recovery scored 1/2 because
the generic Integrations guidance did not explain how to refresh a cached
catalog. One Desktop answer exposed an opaque source reference and another
included a secondary sensor the owner had not asked about. Ten independent
DOM checks verified the existing Settings component’s snapshot label, read
badge, write badge for the conflicting legacy tool, and exact approval URI.
The review exercised Desktop IPC and mocked Settings IPC. It did not assess
native viewport layout or assistive technology.

**Sensei — PASS.** All 16 live Spanish turns selected the approved resource
and grounded the answer in the sensor’s value, unit, availability, and
supported time scope. Scripted controls established the dispatch boundary
and the authorized reroute after a legacy proposal. The scores were
ownership 2/2, insight 2/2, resilience 1/2, accountability 2/2, resourcefulness
2/2, and proactiveness 2/2. Creativity was unexercised. Resilience drew on
live unavailable-reading behavior and scripted reroute evidence.
