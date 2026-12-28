import { useState } from "react";
import { daemonRequest } from "./api";
import { resolveLocalReminderTime } from "./ownerReminderTime";

type Grant = {
  label: string; available: boolean; destination: string; version: string | null;
  activity: string | null; expires_at: string | null; managed: boolean;
  status: "off" | "active" | "paused" | "expired" | "revoked";
};
type Snapshot = { destinations: Grant[]; cancelled?: number };
const deviceZone = Intl.DateTimeFormat().resolvedOptions().timeZone;

function GrantCard({ item, busy, change }: {
  item: Grant; busy: boolean; change: (params: Record<string, unknown>) => void;
}) {
  const [editing, setEditing] = useState(false);
  const [standing, setStanding] = useState(false);
  const [managed, setManaged] = useState(false);
  const [error, setError] = useState("");
  const current = item.status !== "off" && item.status !== "revoked";
  const params = { destination: item.destination, version: item.version };
  const status = !item.available ? "Unavailable" : item.status === "active" ? "Enabled"
    : item.status === "paused" ? "Paused" : item.status === "expired" ? "Expired" : "Off";
  function edit() {
    setStanding(current && item.activity === null);
    setManaged(false);
    setError("");
    setEditing(true);
  }
  return <article className="time-card" aria-label={item.label}>
    <div className="time-row"><strong>{item.label}</strong><small>{status}</small></div>
    {current && <p>{item.expires_at ? <>{item.activity} · Ends {new Date(item.expires_at).toLocaleString()} ({deviceZone})</>
      : "All activities until revoked"}</p>}
    {item.available && item.status === "active" && <p>{item.managed
      ? "Alphonse can create, update and cancel its proactive reminders."
      : "Alphonse can only create proactive reminders."}</p>}
    {editing ? <form className="time-form" onSubmit={event => {
      event.preventDefault();
      const data = new FormData(event.currentTarget);
      const activity = standing ? null : String(data.get("activity") || "").trim();
      let expires_at = null;
      if (!standing) {
        if (!activity) return setError("Enter the activity to cover.");
        try {
          expires_at = resolveLocalReminderTime(String(data.get("until")));
          if (Date.parse(expires_at) <= Date.now()) throw Error();
        } catch { return setError("Choose an unambiguous future time on this computer."); }
      }
      change({ ...params, action: "allow", confirm_create: true, ...(managed && { confirm_manage: true }), activity, expires_at });
    }}>
      <label>Permission
        <select value={standing ? "standing" : "activity"} disabled={busy} onChange={e => {
          setStanding(e.target.value === "standing");
          setManaged(false);
        }}>
          <option value="activity">One activity</option>
          <option value="standing">All activities until revoked</option>
        </select>
      </label>
      {!standing && <>
        <label>Activity<input name="activity" required disabled={busy} defaultValue={current ? item.activity ?? "" : ""} /></label>
        <label>Ends on this computer ({deviceZone})<input name="until" type="datetime-local" required disabled={busy} /></label>
      </>}
      <p>Allow Alphonse to create one-time reminders during {standing ? "any activity until you revoke access" : "this activity until the time above"} and send them only to this chat.</p>
      <label className="time-check">
        <input type="checkbox" checked={managed} disabled={busy} onChange={e => setManaged(e.target.checked)} />
        Also let Alphonse update or cancel these reminders
      </label>
      <p>If selected, Alphonse can adapt pending checks it creates under this permission as you report progress. Reminders you request individually stay separate.</p>
      {item.status === "active" && <p>Saving replaces your current permission and cancels its unsent proactive reminders.</p>}
      {error && <p role="alert">{error}</p>}
      <div className="time-actions">
        <button type="submit" className="time-primary" disabled={busy}>
          {managed ? "Allow reminders and changes" : "Allow proactive reminders"}
        </button>
        <button type="button" onClick={() => setEditing(false)} disabled={busy}>Cancel</button>
      </div>
    </form> : <div className="time-actions">
      {item.available && <button disabled={busy} onClick={edit}>{current ? "Review and change" : "Set up"}</button>}
      {item.available && item.status === "active" && <button disabled={busy} onClick={() => change({ ...params, action: "pause" })}>Pause</button>}
      {current && <button className="time-stop" disabled={busy} onClick={() => change({ ...params, action: "revoke" })}>Revoke</button>}
    </div>}
  </article>;
}

/** Loading never repeats a mutation. The server checks the exact version the owner saw. */
export function OwnerReminderGrants() {
  const [items, setItems] = useState<Grant[]>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  async function change(params: Record<string, unknown>) {
    if (busy) return;
    setBusy(true);
    setNotice("");
    setError("");
    try {
      const result = await daemonRequest<Snapshot>("experimental_owner_reminder_grants", params);
      if (!Array.isArray(result?.destinations)) throw Error();
      if (params.action !== "list") {
        const updated = result.destinations.find(item => item.destination === params.destination);
        if (!Number.isInteger(result.cancelled) || (updated?.version === params.version)
          || (params.action === "allow" && (updated?.status !== "active"
            || updated.managed !== (params.confirm_manage === true)))
          || (params.action === "pause" && updated?.status !== "paused")
          || (params.action === "revoke" && updated && updated.status !== "revoked")) throw Error();
        setNotice("Permission updated." + (result.cancelled ? " Pending proactive reminders cancelled: " + result.cancelled + "." : ""));
      }
      setItems(result.destinations);
    } catch {
      setItems(undefined);
      setError(params.action === "list" ? "Permissions unavailable." : "Change unconfirmed. Check the current permission before trying again.");
    } finally {
      setBusy(false);
      if (params.action !== "list") window.dispatchEvent(new CustomEvent("owner-reminders-changed", { detail: "authority" }));
    }
  }
  return <details onToggle={event => {
    if (event.currentTarget.open) void change({ action: "list" });
  }}>
    <summary>Proactive Telegram reminders</summary>
    <div className="time-form">
      <p>Let Alphonse schedule useful checks as you chat. You choose whether it can change them.</p>
      <p>Pausing, replacing or revoking permission cancels unsent proactive checks. A send already in progress may arrive. Reminders you asked for individually stay scheduled.</p>
      {error && <p role="alert">{error} <button disabled={busy} onClick={() => void change({ action: "list" })}>Check again</button></p>}
      {notice && <p role="status">{notice}</p>}
      {busy && <p role="status">Checking permissions…</p>}
      {items?.length === 0 && <p>Connect a private Telegram chat for this owner to get started.</p>}
      {items?.map(item => <GrantCard key={item.destination + item.version} item={item} busy={busy} change={change} />)}
    </div>
  </details>;
}
