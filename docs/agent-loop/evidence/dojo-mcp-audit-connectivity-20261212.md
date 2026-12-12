# MCP discovery in the integration audit

[Issue #370](https://github.com/khabaznak/alphonse-agent/issues/370) · December 12, 2026

The rehearsal used the normal authenticated Desktop owner socket. The client
picked up and acknowledged one report per turn. The saved assistant message
matched the delivered text. A disposable SQLite database held fictional
connections and a synthetic history. The fixture captured MCP protocol calls
through a simulated transport and used simulated Gmail, Calendar, and OAuth.

## Baseline and candidate

On `dc584389caa737c963234cdd80c7ed4b57b96e4c`, the audit catalog did not
offer the existing connection check after detailed inventory. Only Workshop
MCP, which had an approved capability read, received any MCP requests. The
delivered report left both Gateway and Archive unverified.

On the candidate, the scripted owner followed the same audit goal. The English
and Spanish runs each reported six connections. Calendar’s simulated rejection
and Archive’s unreachable endpoint left the independent Gmail and Workshop
checks available.

| Saved MCP server | Independent transport observations | Delivered finding |
| --- | --- | --- |
| Archive | One failed discovery request | The saved endpoint could not be reached. No capability read was verified. |
| Gateway | Discovery and tool listing succeeded. It had zero approved capability reads. | The server returned a tool catalog. No capability read was verified. |
| Workshop | Discovery and tool listing during one approved status read. | The approved read returned a verified result. Other capabilities remained unverified. The report did not claim a separate connection check. |

The mixed runs each used seven scripted model calls whose synthetic usage
was 700 input tokens and 140 output tokens. The English run took 1.618 seconds
and the Spanish run took 1.595 seconds. The wire trace contained zero write
calls, and the report and prompts omitted all credential, endpoint and
provider-content canaries.

## Controls

- Archive’s saved revision changed after tool selection. The checkpoint
  recorded `read_not_dispatched` and Archive received zero requests. The
  report still included the independently checked Gateway, Workshop, Gmail,
  and Calendar findings.
- Gateway’s revision changed before Desktop pickup. The checkpoint withheld
  its earlier discovery receipt. The acknowledged report left Gateway
  unverified and retained the other findings.
- A three-action limit yielded a partial report with the confirmed Calendar
  outcome, Archive’s failed discovery attempt, and each unchecked connection.
  The only MCP request went to Archive.
- When Workshop’s approved read timed out, a separate discovery probe verified
  its connection. The report preserved the capability failure and the other
  findings. The timeout remained distinct from successful discovery.

The focused regression suite passed 67 cases in 57.25 seconds, including the
normal direct connection check, the unresolved-write fence, and the managed
MCP grants and transport. The staged test commands and fixture cases are in
the [integration audit Dojo](../dojo-integration-audit.md). The scripted runs
establish the exercised harness and delivery behavior. They leave open model
judgment, installed Desktop rendering, live provider reliability, and human
receipt. No model inference or live provider charges were incurred by the
scripted runs.
