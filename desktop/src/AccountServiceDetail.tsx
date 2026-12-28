import { useState } from "react";
import { diagnosticCopy } from "./integrationDiagnostic";
import { isGrantCurrent, isOwnerCalendarEditGrant, isOwnerReadGrant, type Catalog, type Connection, type Grant } from "./integrationManagement";

export type AccountServiceDetailProps = {
  catalog: Catalog;
  provider: string;
  capability: string;
  busy: boolean;
  onRefresh: () => void;
  onConnect: (label: string, capabilities: string[]) => void;
  onReconnect: (connection: Connection, capabilities: string[]) => void;
  onRefreshAccess?: (connection: Connection, grant: Grant) => void;
  onGrant: (connection: Connection) => void;
  onGrantContent?: (connection: Connection) => void;
  onAddGmailLabel?: (connection: Connection) => void;
  onEditGmailLabel?: (connection: Connection, grant: Grant) => void;
  onSetGmailTelegramDelivery?: (grant: Grant, target: string | null) => void;
  onPause: (connection: Connection) => void;
  onDisconnect: (connection: Connection) => void;
  onRetryDeletion: (connection: Connection) => void;
};

function GmailTelegramDelivery({ grants, target, busy, onChange }: {
  grants: Grant[]; target: string | null; busy: boolean;
  onChange: (grant: Grant, target: string | null) => void;
}) {
  const { language, gmailTelegram: copy } = diagnosticCopy();
  return <section className="project-detail" aria-label={copy.heading} lang={language}>
    <h4>{copy.heading}</h4>
    <p>{copy.description}</p>
    {target ? <ul>{grants.map(grant => {
      const label = grant.resources[0] === "INBOX" ? copy.inbox : grant.gmail_label_name || grant.resources[0];
      const action = grant.telegram_delivery_enabled ? copy.stop : copy.allow;
      return <li key={grant.grant_id}>
        <p>{label} · {grant.telegram_delivery_enabled ? copy.enabled : copy.disabled}</p>
        <button type="button" disabled={busy} aria-label={`${action} · ${label}`}
          onClick={() => onChange(grant, grant.telegram_delivery_enabled ? null : target)}>{action}</button>
      </li>;
    })}</ul> : <p>{copy.needsLink}</p>}
  </section>;
}

function accountStatus(account: Connection, capability: string): string {
  if (account.credential_deletion_pending || account.revocation_pending) return "Removal needs attention";
  if (account.status === "connected" && !account.capabilities.includes(capability)) return "Service not enabled";
  if (account.status === "connected" && (account.credential_health === "absent" || account.credential_health === "credential_backend_unavailable" || account.access_token_status === "unavailable")) return "Credentials unavailable";
  if (account.status === "connected") return "Connected";
  if (account.status === "reauth_required" || account.status === "consent_required")
    return account.capabilities.length ? "Reconnect required" : "Finish connecting";
  if (account.status === "paused") return "Paused";
  if (account.status === "disconnected") return "Disconnected";
  return "Account needs attention";
}

/** An account is a stored connection, not a deduplicated provider identity. */
export function AccountServiceDetail(props: AccountServiceDetailProps) {
  const { catalog, provider, capability, busy } = props;
  const [label, setLabel] = useState("");
  const [newScopes, setNewScopes] = useState<string[]>([capability]);
  const [scopeSelections, setScopeSelections] = useState<Record<string, string[]>>({});
  const ownerSetup = catalog.owner_gmail_setup_only || catalog.owner_google_setup_only;
  const ownerCalendar = catalog.owner_google_setup_only === true && provider === 'google' && capability === 'calendar_read';
  const ownerCalendarEdit = catalog.owner_google_setup_only === true && provider === 'google' && capability === 'calendar_write';
  const records = catalog.connections.filter(account => account.provider === provider
    && (!catalog.owner_google_setup_only || account.capabilities.length === 0 || account.capabilities.includes(capability)));
  const availableScopes = catalog.providers.find(item => item.provider === provider)?.capabilities || [];
  const configured = catalog.providers.some(item => item.provider === provider && item.capabilities.includes(capability));
  const service = provider === "google" ? (ownerCalendarEdit ? "Google Calendar editing" : capability === "calendar_read" ? "Google Calendar" : "Gmail") : "Outlook / Hotmail";
  const canAdd = configured && !busy;

  const visible = records.filter(account => account.status !== "disconnected");
  const removed = records.filter(account => account.status === "disconnected");
  const accountRow = (account: Connection) => {
        const index = records.indexOf(account);
        const repeated = records.filter(item => item.display_name === account.display_name).length > 1;
        const name = account.display_name || "Account";
        const title = repeated ? `${name} · account ${index + 1}` : name;
        const ownerGmail = catalog.owner_gmail_setup_only === true && provider === 'google' && capability === 'mail_read';
        const status = accountStatus(account, capability);
        const readGrant = catalog.grants.find(grant => grant.connection_id === account.connection_id
          && (ownerCalendarEdit ? isOwnerCalendarEditGrant(catalog, grant) : isOwnerReadGrant(catalog, grant, capability))
          && isGrantCurrent(grant));
        const contentGrants = ownerGmail ? catalog.grants.filter(grant => grant.connection_id === account.connection_id
          && isOwnerReadGrant(catalog, grant, 'mail_content_read')) : [];
        const inboxGrant = contentGrants.find(grant => grant.resources[0] === 'INBOX' && isGrantCurrent(grant));
        const labelGrants = contentGrants.filter(grant => grant.resources[0] !== 'INBOX');
        const combined = ownerSetup && account.capabilities.some(value => value !== capability);
        const desired = scopeSelections[account.connection_id] || (account.capabilities.length ? account.capabilities : [capability]);
        const supported = desired.length > 0 && desired.every(value => availableScopes.includes(value));
        const reconnectable = configured && supported && !combined && !account.credential_deletion_pending;
        const reconnect = status === "Reconnect required" || status === "Finish connecting" || status === "Paused" || status === "Disconnected";
        const refreshable = ownerGmail && reconnectable && status === "Connected"
          && account.access_token_status === "refresh_required" && Boolean(props.onRefreshAccess);
        const refreshGrant = readGrant || inboxGrant || labelGrants.find(isGrantCurrent);
        const manageable = status === "Connected";
        return <section className="mockup-settings-row" key={account.connection_id} aria-label={title}>
          <div><h3>{title}</h3><p>{status}</p>
            {status === "Reconnect required" && <p>Sign in again with {provider === "google" ? "Google" : "Microsoft"} to restore access.</p>}
            {(ownerCalendar || ownerGmail) && manageable && account.access_token_status === "refresh_required" &&
              <p>Alphonse will try to renew access automatically on the next {ownerCalendar ? "calendar check" : "Gmail search"}.</p>}
            {status === "Credentials unavailable" && <p>Credential storage could not provide access. Check account and credential storage before retrying.</p>}
            {status === "Service not enabled" && <p>This saved connection does not include {service} access.</p>}
            {ownerGmail && manageable && !readGrant && !inboxGrant && <p>Grant INBOX access before asking for the unread count.</p>}
            {ownerCalendar && status === "Connected" && !readGrant && <p>Grant access to one calendar before asking about its events.</p>}
            {ownerCalendarEdit && status === "Connected" && !readGrant && <p>Grant access to the one calendar Alphonse may edit.</p>}
            {combined && <p>This connection includes other services; reconnecting it here is unavailable to preserve its existing permissions.</p>}
            {account.credential_deletion_pending && <p>Local credential deletion is pending.</p>}
            {account.revocation_pending && <p>Provider revocation is pending; local access is stopped.</p>}
            {ownerGmail && catalog.gmail_telegram_delivery_target !== undefined && props.onSetGmailTelegramDelivery
              && contentGrants.some(isGrantCurrent) && <GmailTelegramDelivery
                grants={contentGrants.filter(isGrantCurrent)} target={catalog.gmail_telegram_delivery_target}
                busy={busy} onChange={props.onSetGmailTelegramDelivery} />}
          </div>
          <div>
            {reconnect && <button type="button" disabled={busy || !reconnectable} onClick={() => props.onReconnect(account, desired)}>{status === "Finish connecting" ? "Finish connecting" : "Reconnect"}</button>}
            {manageable && ownerGmail && catalog.owner_gmail_content_setup && props.onGrantContent &&
              <button type="button" disabled={busy} onClick={() => props.onGrantContent?.(account)}>
                {inboxGrant ? 'Manage Inbox content access' : 'Grant Inbox content access'}
              </button>}
            {manageable && ownerGmail && catalog.owner_gmail_label_setup && props.onAddGmailLabel &&
              <button type="button" disabled={busy} onClick={() => props.onAddGmailLabel?.(account)}>Add label access</button>}
            {manageable && catalog.owner_gmail_label_setup && props.onEditGmailLabel && labelGrants.map(grant =>
              <button type="button" key={grant.grant_id} disabled={busy} onClick={() => props.onEditGmailLabel?.(account, grant)}>
                Manage access to {grant.gmail_label_name}
              </button>)}
            {manageable &&
              <button type="button" disabled={busy} onClick={() => props.onGrant(account)}>
                {ownerGmail && catalog.owner_gmail_content_setup ? 'Manage unread-count access' : 'Manage access'}
              </button>}
            <details><summary>More options</summary><div className="dialog-actions">
              {refreshable && refreshGrant && <button type="button" disabled={busy} onClick={() => props.onRefreshAccess?.(account, refreshGrant)}>Refresh access</button>}
              {!ownerSetup && availableScopes.length > 1 && <fieldset><legend>Permissions for reconnection</legend>{availableScopes.map(scope => <label key={scope}><input type="checkbox" checked={desired.includes(scope)} onChange={event => setScopeSelections(current => ({ ...current, [account.connection_id]: event.target.checked ? [...desired, scope] : desired.filter(value => value !== scope) }))} /> {scope === 'mail_read' ? 'Read mail' : scope === 'calendar_read' ? 'Read calendar events' : scope}</label>)}</fieldset>}
              {account.status === "connected" && <button type="button" disabled={busy || !reconnectable || account.credential_health === 'credential_backend_unavailable'} onClick={() => props.onReconnect(account, desired)}>Reconnect</button>}
              {account.status === "connected" && <button type="button" disabled={busy} onClick={() => props.onPause(account)}>Pause</button>}
              {account.credential_deletion_pending && <button type="button" disabled={busy} onClick={() => props.onRetryDeletion(account)}>Retry credential deletion</button>}
            </div></details>
            {account.status !== "disconnected" && <button type="button" className="integration-remove-account" disabled={busy} onClick={() => props.onDisconnect(account)}>Remove account…</button>}
          </div>
        </section>;
  };
  return <div className="account-service-detail">
    <p>{provider === "google" && capability === "mail_read"
      ? (catalog.owner_gmail_label_setup
        ? "Choose which Gmail labels Alphonse can search and summarize in Desktop. You can grant Inbox unread counts on their own."
        : catalog.owner_gmail_content_setup
        ? "Inbox content access enables search, summaries, and unread counts in Desktop. You can also grant access to unread counts alone."
        : "Connect Gmail, then grant access to your INBOX to ask for an unread count.")
      : ownerCalendarEdit ? 'Google consent covers all calendars in the account. In Alphonse, choose one calendar and approve each edit in Desktop.' : ownerCalendar ? 'Connect Google Calendar, then choose one calendar for agenda questions in Desktop.' : `Connect an account to use ${service}.`}</p>
    <button type="button" className="integration-link" disabled={busy} onClick={props.onRefresh}>Refresh account status</button>
    {visible.length > 0 && <div className="mockup-settings-rows" aria-label={`${service} accounts`}>{visible.map(accountRow)}</div>}
    {removed.length > 0 && <details className="integration-removed-accounts"><summary>Removed accounts ({removed.length}){removed.some(account => account.credential_deletion_pending || account.revocation_pending) ? ' · cleanup needs attention' : ''}</summary><p>These recovery records remain available for pending cleanup or reconnection.</p><div className="mockup-settings-rows">{removed.map(accountRow)}</div></details>}
    {!configured && <p role="status">Provider setup is required before an account can be connected.</p>}
    <details className="integration-connect-form"><summary>{visible.length ? "Add another account" : "Connect an account"}</summary>
      <form onSubmit={event => { event.preventDefault(); if (canAdd && label.trim() && newScopes.length) props.onConnect(label.trim(), newScopes); }}>
        <div className="form-field"><label htmlFor="integration-account-label">Account label</label>
          <input id="integration-account-label" required value={label} onChange={event => setLabel(event.target.value)} disabled={!canAdd} />
        </div>{!ownerSetup && availableScopes.length > 1 ? <fieldset><legend>Permissions</legend>{availableScopes.map(scope => <label key={scope}><input type="checkbox" checked={newScopes.includes(scope)} onChange={event => setNewScopes(event.target.checked ? [...newScopes, scope] : newScopes.filter(value => value !== scope))} /> {scope === 'mail_read' ? 'Read mail' : scope === 'calendar_read' ? 'Read calendar events' : scope}</label>)}</fieldset> : <p>{capability === "mail_read" ? "You will review mail access with the provider." : "You will review calendar access with the provider."}</p>}
        <button type="submit" disabled={!canAdd || !label.trim() || !newScopes.length}>Continue to {provider === "google" ? "Google" : "Microsoft"}</button>
      </form>
    </details>
  </div>;
}
