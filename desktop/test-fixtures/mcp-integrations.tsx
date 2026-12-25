import { useState } from "react";
import { createRoot } from "react-dom/client";
import App, { IntegrationsWorkspace } from "../src/App";
import type { McpDraft, McpServer, McpTool } from "../src/McpIntegrations";
import "../src/styles.css";
import "./mcp-integrations.css";

const options = new URLSearchParams(location.search);
const fullApp = options.get("app") === "1";
const memberOnly = options.get("role") === "member";
const fixtureUser = (member: boolean) => ({ user_id: member ? "member" : "owner", display_name: member ? "Morgan" : "Alex", role: member ? "member" : "admin", is_active: true });
const homeTools: McpTool[] = [
  { name: "homeassistant__GetLiveContext", title: "Get live context", description: "Read current values of entities exposed by Home Assistant.", read_only: options.get("legacy") !== "1", selectable: true },
  { name: "homeassistant__ListAreas", title: "List areas", description: "Read area names from Home Assistant.", read_only: true },
  { name: "homeassistant__HassTurnOn", title: "Turn on a device", description: "Turn on a device by name.", read_only: false, selectable: true },
  { name: "homeassistant__LegacyStatus", title: "Get legacy device status", description: "An older tool without a read-only declaration.", read_only: false, selectable: true },
  { name: "homeassistant__ExperimentalAction", title: "Experimental action", description: "The server supplied unsupported inputs.", read_only: false, selectable: false },
];
const abcTools: McpTool[] = [
  { name: "search", title: "Search documents", description: "Search documents available to the signed-in account.", read_only: true },
  { name: "read", title: "Get document", description: "Read a document available to the signed-in account.", read_only: true },
  { name: "publish", title: "Publish document", description: "Make changes visible in Company ABC.", read_only: false, selectable: true },
];
const libraryTools: McpTool[] = [{ name: "lookup", title: "Look up a reference", description: "Read entries from the public library.", read_only: true }];
const sensorSnapshot: McpTool = { name: "homeassistant://assist/context-snapshot", title: "Home Assistant sensor snapshot",
  description: "Read current values and units from sensors exposed to Home Assistant Assist.", read_only: true };
const seed = (): McpServer[] => [
  { id: "reference", name: "Reference Library", endpoint: "https://library.example/mcp", auth: "public", status: "connected", revision: 1, tools: libraryTools, enabled_tools: ["lookup"] },
  { id: "workspace", name: "Project Workspace", endpoint: "https://workspace.abc.example/mcp", auth: "oauth", status: "reconnect_required", revision: 1, tools: abcTools, enabled_tools: ["search", "publish"] },
  ...(options.get("telegram") === "1" ? [{
    id: "home", name: "Home Assistant", endpoint: "http://homeassistant.local:8123/api/mcp", auth: "bearer" as const,
    status: "connected" as const, revision: 1, tools: homeTools, enabled_tools: [homeTools[0].name, homeTools[2].name],
  }] : []),
];
let servers = seed();
let drafts = new Map<string, McpDraft & { serverId?: string; finish?: number }>();
let fixtureMember = memberOnly;
let cancelFirstSignIn = options.get("oauth") === "cancel";
let sequence = 0;
const calls: { method: string; action?: string }[] = [];
const sampleEndpoint = "https://tools.abc.example/mcp";
const sampleTime = new Date().toISOString();
function mcp(action: string, values: Record<string, unknown>) {
  if (fixtureMember) throw new Error("mcp_admin_required");
  if (action === "list") return { servers };
  if (action === "prepare") {
    const endpoint = String(values.endpoint);
    if (!/^https?:\/\/[^\s]+$/u.test(endpoint)) throw new Error("mcp_endpoint_invalid");
    if (endpoint.includes("offline")) throw new Error("mcp_endpoint_unreachable");
    const existing = servers.find(item => item.id === values.server_id);
    if (!existing && servers.some(item => item.endpoint === endpoint)) throw new Error("mcp_endpoint_already_added");
    if (values.bearer_token && values.bearer_token !== "disposable-mcp-test-token") throw new Error("McpError: mcp_bearer_rejected");
    if (existing?.auth === "bearer" && !values.bearer_token) throw new Error("mcp_bearer_required");
    if (endpoint.includes("bearer.example") && !values.bearer_token) throw new Error("mcp_authorization_unsupported");
    const profile = endpoint.includes("homeassistant") ? { name: "Home Assistant", auth: "oauth", tools: homeTools } as const
      : endpoint.includes("abc.example") ? { name: "Company ABC", auth: "oauth", tools: abcTools } as const
        : { name: "Reference Library", auth: "public", tools: libraryTools } as const;
    const auth = values.bearer_token ? "bearer" : profile.auth;
    const draft = {
      id: "draft-" + ++sequence, name: existing?.name ?? (String(values.display_name ?? "") || profile.name), endpoint,
      auth, tools: profile.tools, stage: auth === "oauth" ? "signin" as const : "review" as const,
      enabled_tools: existing?.enabled_tools ?? [], serverId: existing?.id,
    };
    drafts.set(draft.id, draft);
    return draft;
  }
  if (action === "cancel") { drafts.delete(String(values.draft_id)); return {}; }
  if (action === "open_signin" || action === "status" || action === "commit") {
    const draft = drafts.get(String(values.draft_id));
    if (!draft) throw new Error("mcp_draft_expired");
    if (action === "open_signin") {
      draft.finish = Date.now() + 150;
      draft.stage = "signin";
      delete draft.error;
    }
    if (action === "status" && draft.finish && draft.finish <= Date.now()) {
      draft.finish = undefined;
      if (cancelFirstSignIn) {
        draft.stage = "failed";
        draft.error = "mcp_signin_cancelled";
        cancelFirstSignIn = false;
      } else draft.stage = "review";
    }
    if (action !== "commit") return { ...draft };
    if (draft.stage !== "review") throw new Error("mcp_draft_pending");
    const existing = servers.find(item => item.id === draft.serverId);
    const result: McpServer = { id: existing?.id ?? "setup-" + ++sequence, name: draft.name, endpoint: draft.endpoint, auth: draft.auth, status: draft.auth === "bearer" && existing?.status === "paused" ? "paused" : "connected", revision: (existing?.revision ?? 0) + 1, tools: draft.tools, enabled_tools: values.tool_names as string[] };
    servers = [...servers.filter(item => item.id !== result.id), result];
    drafts.delete(draft.id);
    return result;
  }
  const server = servers.find(item => item.id === values.server_id);
  if (!server || server.revision !== values.revision) throw new Error("mcp_revision_mismatch");
  if (action === "refresh_tools" && server.status === "connected") {
    if (options.get("refresh") === "fail") throw new Error("mcp_endpoint_unreachable");
    const tools = server.id === "home" ? [...homeTools, sensorSnapshot] : server.tools;
    const draft = { ...server, id: "draft-" + ++sequence, serverId: server.id, stage: "review" as const, tools };
    drafts.set(draft.id, draft);
    return draft;
  }
  if (action === "remove") { servers = servers.filter(item => item.id !== server.id); return { removed: true, credential_cleanup_pending: false }; }
  if (action !== "update_tools" && action !== "pause" && action !== "resume") throw new Error("Unsupported fixture action.");
  const enabled = action === "update_tools" ? values.tool_names as string[] : server.enabled_tools;
  const result: McpServer = { ...server, revision: server.revision + 1,
    status: action === "pause" ? "paused" : action === "resume" ? "connected" : server.status,
    enabled_tools: enabled,
  };
  servers = servers.map(item => item.id === result.id ? result : item);
  return result;
}

const revisions = ["mail_read"];
Object.assign(window, { __mcpFixtureCalls: calls, __TAURI_INTERNALS__: { invoke: async (command: string, args?: {
  method: string; params?: { action?: string; values?: Record<string, unknown> };
}) => {
  if (command === "ensure_daemon") return;
  if (command !== "daemon_request" || !args) throw new Error("Unsupported fixture command.");
  const { method, params = {} } = args;
  calls.push({ method, action: params.action });
  if (method === "mcp_management") return mcp(params.action ?? "", params.values ?? {});
  if (method === "integrations") return { integrations: [{ provider_key: "telegram", integration: { enabled: false } }] };
  if (method === "optional_management" && params.action === "catalog") {
    const user = fixtureUser(fixtureMember);
    return { actor_user_id: user.user_id, members: [user], grants: [], providers: [
      { provider: "google", capabilities: ["mail_read", "calendar_read"] },
      { provider: "microsoft", capabilities: ["outlook_inbox_unread"] },
    ], owner_google_setup_only: !fixtureMember, owner_outlook_inbox_setup: !fixtureMember,
    connections: fixtureMember ? [] : [{ provider: "google", connection_id: "gmail", display_name: "Gmail", capabilities: revisions,
      status: "connected", revision: 1, credential_health: "available", access_token_status: "available" }],
    bindings: [], skills: [], projects: [], sources: [],
    };
  }
  if (method === "current_user") return { onboarded: true, workspace_configured: true, user: fixtureUser(fixtureMember) };
  if (method === "settings") return { workspace_root: "/synthetic", workspace_configured: true };
  if (method === "timezone_settings") return { timezone: "UTC" };
  if (method === "desktop_poll") return { messages: [], events: [], ui_events: [], questions: [], projects: [], next_sequence: 0, next_ui_sequence: 0, daemon_id: "mcp-fixture" };
  if (method === "desktop_conversation_history") return {
    private_cards_checked: !fixtureMember,
    messages: fixtureMember ? [] : [
      { id: "fixture-request", role: "user", source: "desktop", created_at: sampleTime, sequence: 1,
        content: "Alphonse, please integrate with the Company ABC MCP.\n" + sampleEndpoint },
      { id: `owner:${"a".repeat(32)}`, role: "assistant", source: "desktop", created_at: sampleTime, sequence: 2,
        content: "I drafted a connection using the endpoint you provided. Review the endpoint in Settings to continue.",
        private_card: { provider: "mcp_setup", draft: { endpoint: sampleEndpoint, display_name: "Company ABC" } } },
    ],
  };
  if (method === "desktop_mark_conversation_seen") return {};
  if (method === "manageable_projects") return { projects: [] };
  throw new Error("Unsupported fixture method.");
} } });

function Fixture() {
  const [member, setMember] = useState(memberOnly);
  const [revision, setRevision] = useState(0);
  const [dark, setDark] = useState(options.get("theme") === "dark");
  const [setup, setSetup] = useState(false);
  function changeTheme(value: boolean) {
    setDark(value);
    document.documentElement.dataset.alphonseTheme = value ? "dark" : "light";
  }
  return <>
    <header className="mcp-fixture-bar"><span><strong>Desktop component fixture</strong> · Simulated connections</span>
      <div><label htmlFor="fixture-role">View as</label><select id="fixture-role" value={member ? "member" : "admin"} onChange={event => {
        const next = event.target.value === "member"; fixtureMember = next; setMember(next); setSetup(false);
      }}><option value="admin">Admin</option><option value="member">Member</option></select>
      <button type="button" onClick={() => changeTheme(!dark)}>{dark ? "Light mode" : "Dark mode"}</button>
      <button type="button" onClick={() => { servers = seed(); drafts = new Map(); setRevision(current => current + 1); setSetup(false); }}>Reset fixture</button></div>
    </header>
    <div className="mcp-fixture-app">
      <aside className="mcp-fixture-side"><strong>Alphonse</strong><button type="button" disabled={member} onClick={() => setSetup(true)}>Review sample conversation draft</button></aside>
      <div className="settings-workspace"><div className="mcp-workspace">
        <IntegrationsWorkspace key={member + ":" + revision} user={fixtureUser(member).user_id} isAdmin={!member} mcpSetupRequest={setup ? {
          endpoint: sampleEndpoint, displayName: "Company ABC", requestId: String(revision),
        } : undefined} />
      </div></div>
    </div>
  </>;
}
if (options.get("theme") === "dark") document.documentElement.dataset.alphonseTheme = "dark";
if (!fullApp) document.documentElement.dataset.mcpFixture = "true";
createRoot(document.getElementById("root")!).render(fullApp ? <App /> : <Fixture />);
