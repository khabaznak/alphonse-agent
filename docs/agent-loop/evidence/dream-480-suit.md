# Suit review of the Home Assistant pilot

Checked 28 December 2026 UTC. Issue 480, branch codex/dream-480 based on
427fbc8f, design review during implementation. Can a single adult owner
schedule read-only light checks and receive a private suggestion?

**Advisory HOLD for live accounts due to missing evidence.** No established
violation. Shipping dormant code is reasonable if the daemon denies all
unqualified reads, including previously saved grants. This review covers
self-hosted Home Assistant and signed-in Codex only. Keep mail, Calendar,
Telegram-derived evidence and other model providers outside this pilot.

## What crosses the boundary

At review time dream_sources._home still emitted names and several sensor
classes. That conflicts with the proposed light-only disclosure. Verify the
replacement before activation. The [earlier rehearsal](dream-integrations-runtime.md)
used fictional sources and a real model. It cannot establish operator authority
or prove the new controls. I ran no household transactions.

The intended path is owner Desktop approval, scheduled daemon, owner messages,
directly supported memories and optional commitment context to OpenAI via
the ChatGPT-authenticated Codex CLI for planning. If selected, the approved
MCP snapshot or GetLiveContext may return a broader set of exposed entities to
the local daemon. Keep the search local. Only a current count of matching
lights on and coverage should accompany context to Codex for study. A count
combined with a query and conversation may identify a room or person.
Avoid promises of anonymity. Return an optional private Desktop proposal,
never device commands or automatic messages. Review SQLite proposals,
citations, suppression keys, status and token counts, composer drafts,
temporary CLI files, diagnostics and logs. The proposed 24-hour expiry with
cleanup on next access or tick cannot guarantee deletion from offline disks,
backups, SQLite journals, relay or provider systems.

## Provider findings

- **Supported in design, authority unverified.** [Home Assistant MCP configuration](https://www.home-assistant.io/integrations/mcp_server/)
  (undated, configuration options) supports exposed entities and read-only
  mode on the main URL. Individual URLs can also control devices. Prefer a
  read-only main endpoint limited to exposed light entities and independently
  enforce the operation locally. [Core licence](https://github.com/home-assistant/core/blob/dev/LICENSE.md)
  (Apache 2.0 §§2–4, January 2004) licenses software. Establish endpoint
  ownership and authority for onward processing separately. For remote
  endpoints identify each relay first. [Nabu Casa terms](https://www.nabucasa.com/terms-of-service/)
  (§1 and optional services, 16 September 2017) and [website privacy policy](https://www.nabucasa.com/privacy-policy/)
  (changes through 28 May 2020) do not establish the operator's Link contract.
- **Unverified account and automation scope.** The [OpenAI index](https://openai.com/policies/)
  and [Codex plan guidance](https://help.openai.com/en/articles/11369540-using-codex-with-your-chatgpt-plan)
  (Terms for using Codex, updated two days before review) distinguish
  personal and organizational access. Confirm the accepting individual or
  organization, region, subscription, workspace, applicable order and amendments.
  [Terms of Use](https://openai.com/policies/terms-of-use/) (1 January 2026,
  registration, using services and content) and [European terms](https://openai.com/policies/eu-terms-of-use/)
  (updated 16 January 2026, using services) restrict credential sharing and
  automated extraction. [CLI guidance](https://learn.chatgpt.com/docs/non-interactive-mode)
  (Authenticate in automation, undated) documents scripting. If unresolved,
  ask counsel whether the applicable agreement permits scheduled household
  analysis and storage of structured suggestions through this signed-in CLI.
  For organizational use check [Services Agreement](https://openai.com/policies/services-agreement/)
  (1 January 2026, §§3–5, 11.3) for individual seats, permissions, permitted
  extraction, processing and deletion exceptions. [Service Terms](https://openai.com/policies/service-terms/)
  (14 December 2026, opening precedence clause and §§4, 14) govern conflicts.
  Keep owner oversight and limits where agentic terms apply.
- **Supported purpose, unverified input rights.** [Usage Policies](https://openai.com/policies/usage-policies/)
  (17 December 2026, Respect privacy) prohibit unauthorized monitoring.
  Obtain appropriate permissions for all context including third-party and
  child information. Exclude occupancy profiling and sensitive inferences.
  Verify training opt-out for personal accounts and avoid feedback on these
  tasks under [Codex data controls](https://help.openai.com/en/articles/5722486-how-your-data-is-used-to-improve-model-performance)
  (Codex and feedback, updated 11 hours before review). Organizational
  §4.2 limits improvement use absent agreement. Check actual retention,
  administrative access and transfers under the applicable plan and
  [Privacy Policy](https://openai.com/policies/privacy-policy/) (10 September
  2026, sharing and retention). Ephemeral CLI sessions limit local files only.

## Disposable qualification check

Use two synthetic owners and two CLI identities on the same model. Verify zero
integrated dispatch before approval, after identity or endpoint changes and
with forged mail grants. Supply hostile aliases, presence sensors and lights.
Inspect both model payloads and the MCP arguments. Require no raw device data
or forwarded search, no write and at most an evidenced suggestion. Revoke
during inference, restart, inspect local stores and block stale draft delivery.
Record residual copies and verify the actual deployment facts privately before
enabling live access.
