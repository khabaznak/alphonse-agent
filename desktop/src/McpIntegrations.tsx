import { useCallback, useEffect, useId, useRef, useState, type FormEvent, type ReactNode } from "react";
import { daemonRequest } from "./api";
import "./mcpIntegrations.css";

export type McpSetupRequest = { endpoint: string; displayName?: string; requestId: string };
export type McpTool = { name: string; title?: string; description: string; read_only: boolean; selectable?: boolean };
type McpAuth = "public" | "oauth" | "bearer";
export type McpServer = {
  id: string; name: string; endpoint: string; auth: McpAuth;
  status: "connected" | "paused" | "reconnect_required"; revision: number;
  tools: McpTool[]; enabled_tools: string[]; telegram_tool_names?: string[];
};
export type McpDraft = {
  id: string; name: string; endpoint: string; auth: McpAuth;
  stage: "signin" | "review" | "failed"; error?: string;
  tools: McpTool[]; enabled_tools: string[];
};
type View = "overview" | "setup" | "detail" | "tools" | "telegram";
const statuses = {
  connected: "Connected",
  paused: "Paused",
  reconnect_required: "Reconnect required",
} as const;
const authLabels: Record<McpAuth, string> = {
  public: "Public endpoint",
  oauth: "Browser sign-in",
  bearer: "Bearer token",
};
const errors: Record<string, string> = {
  mcp_endpoint_invalid: "Enter a valid HTTPS MCP endpoint or a local Home Assistant address.",
  mcp_endpoint_not_found: "The server could not find this MCP endpoint. Check the full MCP URL, including its path, such as /api/mcp for Home Assistant.",
  mcp_endpoint_unreachable: "Couldn’t reach the server. Check the address and whether the server is online, then retry.",
  mcp_endpoint_already_added: "This endpoint is already listed in Integrations.",
  mcp_signin_cancelled: "Sign-in was canceled. You can try again.",
  mcp_signin_failed: "Sign-in did not finish. You can try again.",
  mcp_authorization_unsupported: "Browser sign-in is unavailable. If the server gave you a token, enter it in the Bearer token field.",
  mcp_bearer_required: "Enter a bearer token to continue.",
  mcp_bearer_invalid: "Enter the token itself, without the Bearer prefix or spaces.",
  mcp_bearer_rejected: "The server rejected this bearer token. Enter a valid token and try again.",
  mcp_credential_echo: "The server sent the submitted credential back in its response. Connection setup was stopped.",
  mcp_draft_expired: "This setup expired. Check the endpoint again to continue.",
  mcp_revision_mismatch: "The connection changed. Return to Integrations and reopen it.",
  mcp_browser_unavailable: "Couldn’t open the sign-in browser. Try again.",
  mcp_protocol_unsupported: "This endpoint uses an MCP protocol version Alphonse does not support.",
  mcp_tools_unavailable: "Alphonse could not read the server’s tool catalog.",
  mcp_credential_unavailable: "Alphonse could not access this connection’s credentials.",
  mcp_tool_selection_invalid: "The tool selection changed. Check the server’s tools and try again.",
  mcp_server_unavailable: "This connection is unavailable. Refresh the Integrations list.",
  mcp_draft_pending: "Sign-in is already in progress. Return here after you finish.",
  mcp_admin_required: "An administrator must manage MCP servers.",
};
const bearerErrors = new Set([
  errors.mcp_authorization_unsupported, errors.mcp_bearer_required, errors.mcp_bearer_invalid,
  errors.mcp_bearer_rejected, errors.mcp_credential_echo,
]);
function failure(cause: unknown) {
  const message = cause instanceof Error ? cause.message : typeof cause === "string" ? cause : "";
  const code = message.replace(/^(?:McpError|PermissionError|ValueError): /, "");
  return Object.hasOwn(errors, code) ? errors[code] : "Alphonse could not complete this request. Try again.";
}
function request<T>(action: string, values: Record<string, unknown> = {}) {
  return daemonRequest<T>("mcp_management", { action, values });
}
export function McpStatus({ label, tone }: { label: string; tone?: "warning" | "neutral" }) {
  return <span className={`mcp-status${tone ? " " + tone : ""}`}>{label}</span>;
}
function ConnectionStatus({ status }: { status: McpServer["status"] }) {
  return <McpStatus label={statuses[status]} tone={status === "reconnect_required" ? "warning" : status === "paused" ? "neutral" : undefined} />;
}
function draftName(draft: McpDraft) {
  if (draft.name) return draft.name;
  try { return new URL(draft.endpoint).hostname; }
  catch { return "MCP server"; }
}
function ServerGlyph({ server }: { server: McpServer }) {
  return <span className="mcp-glyph" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round">
    <path d={server.name === "Home Assistant" ? "m3 11 9-8 9 8v9H3zm7 9v-6h4v6" : "M8 3v5m8-5v5M6 8h12v3a6 6 0 0 1-12 0zm6 9v4"} />
  </svg></span>;
}
function ConnectionFacts({ name, endpoint, auth }: { name: string; endpoint: string; auth: string }) {
  return <dl className="mcp-facts"><div><dt>Server</dt><dd>{name}</dd></div>
    <div><dt>Authentication</dt><dd>{auth}</dd></div>
    <div><dt>MCP endpoint</dt><dd><code>{endpoint}</code></dd></div>
  </dl>;
}
function isSelectable(tool: McpTool) {
  return tool.selectable ?? tool.read_only;
}
function selectableSelection({ tools, enabled_tools }: Pick<McpServer, "tools" | "enabled_tools">) {
  return enabled_tools.filter(name => tools.some(tool => tool.name === name && isSelectable(tool)));
}
function Tools({ tools, enabled, telegram, onChange, busy }: {
  tools: McpTool[]; enabled: string[]; telegram?: string[];
  onChange?: (next: string[]) => void; busy?: boolean;
}) {
  const effectsId = useId();
  return <>
    {onChange && tools.some(tool => isSelectable(tool) && !tool.read_only) && <p className="mcp-subtle">
      Tools marked <strong>Can make changes</strong> may update data or control devices.
    </p>}
    <ul className="mcp-tool-list">{tools.map((tool, index) => {
      const selectable = isSelectable(tool);
      const checked = selectable && enabled.includes(tool.name);
      const effectId = `${effectsId}-${index}`;
      const effect = selectable ? tool.read_only ? "Read-only" : "Can make changes"
        : tool.selectable === false ? "Unsupported inputs" : "Unavailable";
      const description = <span><strong>{tool.title || tool.name}</strong><small>{tool.description}</small></span>;
      return <li className="mcp-tool-row" key={tool.name}>
        {onChange ? <label><input type="checkbox" checked={checked} disabled={busy || !selectable} aria-describedby={effectId}
          onChange={event => onChange(event.target.checked ? [...enabled, tool.name] : enabled.filter(name => name !== tool.name))} />{description}</label> : <div>{description}</div>}
        <div className="mcp-tool-badges">
          <span id={effectId} className={`mcp-tag${selectable && !tool.read_only ? " mcp-tool-mutation" : ""}`}>{effect}</span>
          {!onChange && selectable && <McpStatus label={checked ? "Enabled" : "Disabled"} tone={checked ? undefined : "neutral"} />}
          {checked && telegram?.includes(tool.name) && <span className="mcp-tag">Telegram</span>}
        </div>
      </li>;
    })}</ul>
  </>;
}
export function IntegrationsHeading({ headingRef }: { headingRef?: React.Ref<HTMLHeadingElement> }) {
  return <header className="mcp-heading">
    <div className="mcp-crumb">Settings <span aria-hidden="true">›</span> Integrations</div>
    <h1 ref={headingRef} tabIndex={-1}>Integrations</h1>
    <p>Manage the accounts and services connected to Alphonse.</p>
  </header>;
}

export function McpIntegrations({ active, setupRequest, renderOverview, onCancelSetup }: {
  active: boolean; setupRequest?: McpSetupRequest;
  renderOverview: (start: ReactNode) => ReactNode;
  onCancelSetup?: () => void;
}) {
  const [view, setView] = useState<View>("overview");
  const [servers, setServers] = useState<McpServer[] | null>(null);
  const [serverId, setServerId] = useState<string | null>(null);
  const server = servers?.find(item => item.id === serverId);
  const [toolRevision, setToolRevision] = useState<number | null>(null);
  const [draft, setDraft] = useState<McpDraft | null>(null);
  const [endpoint, setEndpoint] = useState("");
  const [name, setName] = useState("");
  const [selected, setSelected] = useState<string[]>([]);
  const [reconnect, setReconnect] = useState(false);
  const [requiresBearer, setRequiresBearer] = useState(false);
  const [source, setSource] = useState<"conversation" | "settings">("settings");
  const [waiting, setWaiting] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [listError, setListError] = useState("");
  const [notice, setNotice] = useState("");
  const [removeOpen, setRemoveOpen] = useState(false);
  const handled = useRef<string | null>(null);
  const mounted = useRef(false);
  const draftId = useRef<string | null>(null);
  const inFlight = useRef(false);
  const addButton = useRef<HTMLButtonElement>(null);
  const detailTitle = useRef<HTMLHeadingElement>(null);
  const reviewTitle = useRef<HTMLHeadingElement>(null);
  const endpointInput = useRef<HTMLInputElement>(null);
  const bearerInput = useRef<HTMLInputElement>(null);
  const removeDialog = useRef<HTMLDialogElement>(null);
  const removeButton = useRef<HTMLButtonElement>(null);
  const dialogId = useId();
  const endpointId = useId();
  const nameId = useId();
  const bearerId = useId();
  const overviewId = useId();
  const listSequence = useRef(0);

  const refresh = useCallback(async () => {
    const sequence = ++listSequence.current;
    try {
      const result = await request<{ servers: McpServer[] }>("list");
      if (!Array.isArray(result?.servers)) throw new Error("mcp_server_unavailable");
      if (mounted.current && sequence === listSequence.current) {
        setServers(result.servers); setListError("");
      }
    } catch (cause) {
      if (mounted.current && sequence === listSequence.current) setListError(failure(cause));
    }
  }, []);

  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
      ++listSequence.current;
      if (draftId.current) void request("cancel", { draft_id: draftId.current }).catch(() => {});
    };
  }, []);
  useEffect(() => { if (active) void refresh(); }, [active, refresh]);

  const dropDraft = useCallback(() => {
    const id = draftId.current;
    draftId.current = null;
    setDraft(null); setWaiting(false);
    if (id) void request("cancel", { draft_id: id }).catch(() => {});
  }, []);
  const begin = useCallback((destination = "", label = "", from: "conversation" | "settings" = "settings") => {
    dropDraft(); setEndpoint(destination); setName(label); setSource(from);
    setReconnect(false); setRequiresBearer(false); setError(""); setNotice(""); setView("setup");
  }, [dropDraft]);
  useEffect(() => {
    if (!active || !setupRequest || busy || handled.current === setupRequest.requestId) return;
    handled.current = setupRequest.requestId;
    begin(setupRequest.endpoint, setupRequest.displayName, "conversation");
  }, [active, begin, busy, setupRequest]);

  useEffect(() => {
    if (view === "overview" || !active) return;
    if (view === "setup" && draft?.stage === "review") reviewTitle.current?.focus();
    else if (view === "setup" && !draft && requiresBearer) bearerInput.current?.focus();
    else detailTitle.current?.focus();
  }, [active, draft?.stage, requiresBearer, view]);

  const acceptDraft = (result: McpDraft, retainSelection = reconnect) => {
    if (!mounted.current) {
      void request("cancel", { draft_id: result.id }).catch(() => {});
      return;
    }
    draftId.current = result.id;
    setDraft(result);
    setSelected(retainSelection ? selectableSelection(result) : []);
    if (result.stage !== "signin") setWaiting(false);
    setError(result.error || result.stage === "failed" ? failure(result.error ?? "mcp_signin_failed") : "");
  };

  useEffect(() => {
    if (!active || !waiting || !draft || draft.stage !== "signin") return;
    const id = draft.id;
    let stop = false;
    let timer: number;
    const poll = async () => {
      if (!inFlight.current) {
        try {
          const result = await request<McpDraft>("status", { draft_id: id });
          if (stop || draftId.current !== id) return;
          acceptDraft(result);
          if (result.stage !== "signin") return;
        } catch (cause) {
          if (!stop && draftId.current === id) { setWaiting(false); setError(failure(cause)); }
          return;
        }
      }
      if (!stop) timer = window.setTimeout(() => void poll(), 1200);
    };
    timer = window.setTimeout(() => void poll(), 1200);
    return () => { stop = true; window.clearTimeout(timer); };
  }, [active, draft?.id, draft?.stage, waiting]);

  function run(action: () => Promise<void>) {
    if (inFlight.current) return;
    inFlight.current = true;
    setBusy(true); setError("");
    void action().catch(cause => { if (mounted.current) setError(failure(cause)); }).finally(() => {
      inFlight.current = false;
      if (mounted.current) setBusy(false);
    });
  }
  function enterBearer() {
    dropDraft();
    setRequiresBearer(true); setError("");
    window.requestAnimationFrame(() => bearerInput.current?.focus());
  }
  function changeBearer(existing: McpServer) {
    setEndpoint(existing.endpoint); setName(existing.name); setReconnect(true);
    setSource("settings"); setNotice(""); setView("setup");
    enterBearer();
  }
  function prepare(event?: FormEvent, existing?: McpServer) {
    event?.preventDefault();
    if (inFlight.current) return;
    const input = event ? bearerInput.current : null;
    const bearerToken = input?.value.trim();
    if (input) input.value = "";
    if (requiresBearer && event && !bearerToken) {
      setError(errors.mcp_bearer_required);
      input?.focus();
      return;
    }
    run(async () => {
      if (existing && !event) {
        setEndpoint(existing.endpoint); setName(existing.name); setReconnect(true);
        setRequiresBearer(false); setSource("settings"); setNotice(""); setView("setup");
      }
      dropDraft();
      try {
        const result = await request<McpDraft>("prepare", {
          endpoint: (existing?.endpoint ?? endpoint).trim(),
          display_name: (existing?.name ?? name).trim(),
          ...(existing ? { server_id: existing.id } : {}),
          ...(bearerToken ? { bearer_token: bearerToken } : {}),
        });
        acceptDraft(result, Boolean(existing));
      } catch (cause) {
        const recoverWithToken = bearerErrors.has(failure(cause)) || Boolean(existing);
        window.requestAnimationFrame(() => (recoverWithToken ? bearerInput : endpointInput).current?.focus());
        throw cause;
      }
    });
  }
  function signIn() {
    if (!draft) return;
    run(async () => {
      const result = await request<McpDraft>("open_signin", { draft_id: draft.id });
      if (draftId.current !== draft.id) return;
      acceptDraft(result);
      if (result.stage === "signin" && !result.error) setWaiting(true);
    });
  }
  function applyServer(next: McpServer) {
    ++listSequence.current;
    setServerId(next.id);
    setServers(current => current?.some(item => item.id === next.id)
      ? current.map(item => item.id === next.id ? next : item) : [...(current ?? []), next]);
  }
  function save(event: FormEvent) {
    event.preventDefault();
    if (!draft || !selected.length) return;
    run(async () => {
      const result = await request<McpServer>("commit", { draft_id: draft.id, tool_names: selected });
      if (!mounted.current) return;
      draftId.current = null;
      setDraft(null);
      applyServer(result); setView("detail");
      setNotice(reconnect && result.auth === "bearer" ? `Bearer token saved for ${result.name}.`
        : `${result.name} ${reconnect ? "reconnected" : "added"}.`);
    });
  }
  function editToolAccess(existing: McpServer, channel: "tools" | "telegram") {
    const approved = selectableSelection(existing);
    setToolRevision(existing.revision);
    setSelected(channel === "telegram" ? approved.filter(tool => existing.telegram_tool_names?.includes(tool)) : approved);
    setError(""); setNotice(""); setView(channel);
  }
  function update(action: "pause" | "resume" | "remove" | "update_tools" | "telegram_tools") {
    if (!server) return;
    const editingTools = action === "update_tools" || action === "telegram_tools";
    run(async () => {
      const target = { server_id: server.id, revision: editingTools ? toolRevision : server.revision };
      if (action === "remove") {
        const result = await request<{ credential_cleanup_pending: boolean }>(action, target);
        if (!mounted.current) return;
        setServers(current => current?.filter(item => item.id !== server.id) ?? []);
        setRemoveOpen(false);
        setNotice(`${server.name} removed.${result.credential_cleanup_pending ? " Stored credential cleanup is pending." : ""}`);
        showOverview();
      } else {
        const next = await request<McpServer>(action, { ...target, ...(editingTools ? { tool_names: selected } : {}) });
        if (!mounted.current) return;
        applyServer(next);
        setView("detail");
        setNotice(action === "telegram_tools" ? "Telegram access saved." : action === "update_tools"
          ? "Tool access saved." : `${server.name} ${action === "pause" ? "paused" : "resumed"}.`);
      }
    });
  }
  function showOverview() {
    dropDraft(); setView("overview");
    void refresh();
    window.requestAnimationFrame(() => addButton.current?.focus());
  }
  function exitSetup() {
    setError("");
    if (reconnect) { dropDraft(); setView("detail"); }
    else if (source === "conversation" && onCancelSetup) {
      dropDraft(); setView("overview"); onCancelSetup();
    }
    else showOverview();
  }
  useEffect(() => {
    const dialog = removeDialog.current;
    if (!dialog) return;
    if (removeOpen && !dialog.open) dialog.showModal();
    else if (!removeOpen && dialog.open) dialog.close();
  }, [removeOpen]);

  const flash = notice && <p className="mcp-notice mcp-flash" role="status">{notice}</p>;
  if (view === "overview" || (view !== "setup" && !server)) {
    return renderOverview(<>{flash}<IntegrationsHeading /><section className="mcp-section" aria-labelledby={overviewId}>
      <div className="mcp-section-heading"><div><h2 id={overviewId}>MCP servers</h2><p>Connect a server to give Alphonse access to its tools.</p></div>
        <button ref={addButton} type="button" className="mcp-primary" onClick={() => begin()}>+ Add MCP server</button></div>
      <div className="mcp-card">
        {listError ? <div className="mcp-panel"><p role="alert">{listError}</p><button type="button" onClick={() => void refresh()}>Refresh servers</button></div>
          : servers === null ? <p className="mcp-panel" role="status">Checking MCP servers…</p>
          : !servers.length ? <div className="mcp-panel"><h3>No MCP servers added</h3><p className="mcp-subtle">Add a server using its MCP endpoint URL.</p></div>
          : servers.map(item => {
            const count = item.enabled_tools.length;
            const access = `${count} ${count === 1 ? "tool" : "tools"} ${item.status === "connected" ? "enabled" : "selected"} · Admin only`;
            return <article className="mcp-row" key={item.id}><ServerGlyph server={item} />
              <div><h3>{item.name}</h3><p><code>{item.endpoint}</code></p><small>{access}</small></div>
              <div className="mcp-row-actions"><ConnectionStatus status={item.status} />
                <button type="button" aria-label={`Manage ${item.name}`} onClick={() => { setError(""); setNotice(""); setServerId(item.id); setView("detail"); }}>Manage</button></div>
            </article>;
          })}
      </div>
    </section></>);
  }

  const staleToolEdit = (view === "tools" || view === "telegram") && toolRevision !== server?.revision;
  const screen = staleToolEdit ? "detail" : view;
  const approvedTools = server?.tools.filter(tool => server.enabled_tools.includes(tool.name) && isSelectable(tool)) ?? [];
  const tokenAction = server?.auth === "bearer" ? "Replace bearer token" : "Set bearer token";
  const reconnectTitle = requiresBearer && server?.status !== "reconnect_required" ? tokenAction : `Reconnect ${server?.name ?? name}`;
  const title = screen === "setup" ? reconnect ? reconnectTitle : "Add MCP server"
    : screen === "tools" ? "Edit tool access" : screen === "telegram" ? "Edit Telegram access" : server?.name;
  const description = screen === "setup" ? source === "conversation" ? "Review the setup drafted in Conversation." : "Connect and choose which tools Alphonse can use."
    : screen === "tools" || screen === "telegram" ? server?.name : server?.status === "paused" ? "Tool calls are paused. Resume to restore the saved access."
      : server?.status === "reconnect_required" ? server.auth === "bearer" ? "Enter a new bearer token and review tool access before use."
        : "The sign-in expired. Reconnect and review tool access before use."
      : "Alphonse can use the enabled tools in Desktop admin conversations.";
  const errorMessage = error && <p id={`${endpointId}-error`} className="mcp-notice mcp-error" role="alert">{error}</p>;
  const bearerIssue = bearerErrors.has(error);
  const cancelSetup = <button type="button" onClick={exitSetup} disabled={busy}>Cancel</button>;
  const needsSignIn = draft?.auth === "oauth" && draft.stage !== "review";
  return <div className="mcp-detail" aria-busy={busy || undefined}>
    {flash}
    <header className="mcp-heading"><div className="mcp-crumb"><button type="button" disabled={busy} onClick={() => { setNotice(""); showOverview(); }}>← All integrations</button></div>
      <h1 ref={detailTitle} tabIndex={-1}>{title}</h1><p>{description}</p></header>
    {screen === "setup" && (!draft || (!needsSignIn && draft.stage === "failed")) && <form className="mcp-card mcp-panel mcp-stack" noValidate onSubmit={event => prepare(event, reconnect && server ? server : undefined)}>
      <div className="mcp-field"><label htmlFor={endpointId}>MCP endpoint URL</label><input ref={endpointInput} id={endpointId} type="url" inputMode="url" spellCheck={false} autoComplete="off" value={endpoint}
        onChange={event => setEndpoint(event.target.value)} disabled={busy || reconnect} aria-invalid={error && !bearerIssue ? true : undefined}
        aria-describedby={`${endpointId}-help${error && !bearerIssue ? " " + endpointId + "-error" : ""}`} placeholder="https://service.example/mcp" />
        <small id={`${endpointId}-help`}>Paste the endpoint from the service’s MCP settings or documentation.</small></div>
      {!bearerIssue && errorMessage}
      <div className="mcp-field"><label htmlFor={nameId}>Display name <span>optional</span></label><input id={nameId} value={name}
        onChange={event => setName(event.target.value)} disabled={busy || reconnect} maxLength={50} placeholder="Use the server name" /></div>
      {active && <div className="mcp-field"><label htmlFor={bearerId}>Bearer token {!requiresBearer && <span>optional</span>}</label>
        <input ref={bearerInput} id={bearerId} type="password" autoComplete="off" autoCapitalize="off" spellCheck={false}
          disabled={busy} required={requiresBearer} maxLength={8192} aria-invalid={bearerIssue || undefined}
          aria-describedby={`${bearerId}-help${bearerIssue ? " " + endpointId + "-error" : ""}`} />
        <small id={`${bearerId}-help`}>Paste the token from your MCP server. Alphonse saves it securely after you approve tool access.</small></div>}
      {bearerIssue && errorMessage}
      <div className="mcp-actions">{cancelSetup}<button type="submit" className="mcp-primary" disabled={busy}>{busy ? "Checking endpoint…" : error ? "Retry connection" : "Check endpoint"}</button></div>
    </form>}
    {screen === "setup" && draft && needsSignIn && <section className="mcp-card mcp-panel">
      <h2>Sign in to {draftName(draft)}</h2><p className="mcp-subtle">Continue in your browser so Alphonse can discover the tools available to your account.</p>
      <ConnectionFacts name={draftName(draft)} endpoint={draft.endpoint} auth="Browser sign-in" />
      {errorMessage}{waiting && <p className="mcp-notice" role="status">Waiting for sign-in. Return here after you finish in your browser.</p>}
      <div className="mcp-actions">
        {reconnect || waiting ? cancelSetup : <button type="button" disabled={busy} onClick={() => { dropDraft(); window.requestAnimationFrame(() => endpointInput.current?.focus()); }}>Edit endpoint</button>}
        <button type="button" disabled={busy} onClick={enterBearer}>Use bearer token</button>
        <button type="button" className="mcp-primary" disabled={busy} onClick={signIn}>{waiting || error || draft.stage === "failed" ? "Retry sign-in" : "Open browser to sign in"}</button>
      </div>
    </section>}
    {screen === "setup" && draft?.stage === "review" && <form className="mcp-card mcp-panel" onSubmit={save}>
      <h2 ref={reviewTitle} tabIndex={-1}>Review tool access</h2><p className="mcp-subtle">Select the tools Alphonse can use in admin conversations.</p>
      <ConnectionFacts name={draft.name} endpoint={draft.endpoint} auth={draft.auth === "oauth" ? "Signed in" : authLabels[draft.auth]} />
      <div className="mcp-section"><h3>Discovered tools</h3><Tools tools={draft.tools} enabled={selected} onChange={setSelected} busy={busy} /></div>
      <p className="mcp-tool-meta" role="status">{selected.length ? `${selected.length} selected · Admin only`
        : draft.tools.some(isSelectable) ? "Select at least one tool." : "No tools with supported inputs are available."}</p>
      {errorMessage}<div className="mcp-actions">{cancelSetup}
        {!reconnect && <button type="button" disabled={busy} onClick={() => { dropDraft(); window.requestAnimationFrame(() => endpointInput.current?.focus()); }}>Edit endpoint</button>}
        {reconnect && draft.auth === "bearer" && <button type="button" disabled={busy} onClick={enterBearer}>Edit bearer token</button>}
        <button type="submit" className="mcp-primary" disabled={busy || !selected.length}>{reconnect ? "Save connection" : "Add server"}</button></div>
    </form>}
    {screen === "detail" && server && <>
      {errorMessage}<section className="mcp-card mcp-panel"><div className="mcp-section-heading"><h2>Connection</h2><ConnectionStatus status={server.status} /></div>
        <ConnectionFacts name={server.name} endpoint={server.endpoint} auth={authLabels[server.auth]} />
        <div className="mcp-actions">{(server.auth !== "bearer" || server.status !== "reconnect_required") && <button type="button" disabled={busy}
          onClick={() => changeBearer(server)}>{tokenAction}</button>}
          {server.status === "reconnect_required" ? <button type="button" className="mcp-primary" disabled={busy}
            onClick={() => server.auth === "bearer" ? changeBearer(server) : prepare(undefined, server)}>Reconnect</button>
          : <button type="button" className={server.status === "paused" ? "mcp-primary" : ""} disabled={busy} onClick={() => update(server.status === "paused" ? "resume" : "pause")}>{server.status === "paused" ? "Resume" : "Pause"}</button>}</div>
      </section>
      <section className="mcp-card mcp-panel"><div className="mcp-section-heading"><div><h2>Tool access</h2><p>Admin only</p></div>
        <button type="button" disabled={busy || server.status === "reconnect_required"} onClick={() => editToolAccess(server, "tools")}>Edit tool access</button></div>
        <Tools tools={server.tools} enabled={server.enabled_tools} telegram={server.telegram_tool_names} />
        <div className="mcp-section-heading mcp-telegram-access"><div><h3>Telegram access</h3><p>{approvedTools.length
          ? "Tools marked Telegram can also be used from the admin’s linked private chat."
          : "Enable a tool before granting Telegram access."}</p></div>
          <button type="button" disabled={busy || !approvedTools.length || server.status === "reconnect_required"}
            onClick={() => editToolAccess(server, "telegram")}>Edit Telegram access</button></div>
      </section>
      <section className="mcp-card mcp-panel"><h2>Remove server</h2><p className="mcp-subtle">Disconnect and remove this server from Alphonse.</p>
        <div className="mcp-actions"><button ref={removeButton} type="button" className="mcp-danger" disabled={busy} onClick={() => { setError(""); setRemoveOpen(true); }}>Remove server</button></div></section>
      <dialog ref={removeDialog} aria-labelledby={dialogId} onClose={() => { setRemoveOpen(false); removeButton.current?.focus(); }} onCancel={event => { if (busy) event.preventDefault(); }}>
        <h2 id={dialogId}>Remove {server.name}?</h2><p>Alphonse will stop using this connection and drop its saved tool access. You can add the server again later.</p>
        {removeOpen && errorMessage}<div className="mcp-actions"><button type="button" autoFocus disabled={busy} onClick={() => setRemoveOpen(false)}>Cancel</button>
          <button type="button" className="mcp-danger" disabled={busy} onClick={() => update("remove")}>Remove server</button></div>
      </dialog>
    </>}
    {screen === "tools" && server && <form className="mcp-card mcp-panel" onSubmit={event => { event.preventDefault(); update("update_tools"); }}>
      <h2>Choose enabled tools</h2><p className="mcp-subtle">Disabling a tool also revokes its Telegram access.</p>
      <Tools tools={server.tools} enabled={selected} onChange={setSelected} busy={busy} />
      <p className="mcp-tool-meta" role="status">{selected.length ? `${selected.length} selected · Admin only` : "No tools enabled after saving."}</p>
      {errorMessage}<div className="mcp-actions"><button type="button" disabled={busy} onClick={() => { setError(""); setView("detail"); }}>Cancel</button>
        <button type="submit" className="mcp-primary" disabled={busy}>Save tool access</button></div>
    </form>}
    {screen === "telegram" && server && <form className="mcp-card mcp-panel" onSubmit={event => { event.preventDefault(); update("telegram_tools"); }}>
      <h2>Choose tools for Telegram</h2>
      <p className="mcp-subtle">Alphonse can reuse these tools when the admin asks from their linked private Telegram chat. Clear a tool to revoke its Telegram access.</p>
      <Tools tools={approvedTools} enabled={selected} onChange={setSelected} busy={busy} />
      {errorMessage}<div className="mcp-actions"><button type="button" disabled={busy} onClick={() => { setError(""); setView("detail"); }}>Cancel</button>
        <button type="submit" className="mcp-primary" disabled={busy}>Save Telegram access</button></div>
    </form>}
  </div>;
}
