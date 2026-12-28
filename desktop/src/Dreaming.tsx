import { GooglePrivacy } from "./GooglePrivacy";
import { useEffect, useRef, useState } from "react";
import { MoonStar } from "lucide-react";
import { daemonRequest } from "./api";
import "./dreaming.css";

const frequencies = ["daily", "weekly", "monthly", "quarterly", "yearly"];
const days = [1, 7, 30, 90, 365];
const sources = [
  ["home_assistant", "Home Assistant", "Lights on · count only"],
  ["gmail", "Gmail", "Inbox subjects"],
  ["calendar", "Google Calendar", "Past event titles"],
  ["outlook", "Outlook", "Current unread count"],
] as const;
type Bindings = Record<string, string>;
type Scope = { frequency: string; days: number; integrations?: Bindings; google_reasoning?: true };
type Settings = {
  commitments?: boolean; revision: number; enabled: boolean; scopes: Scope[]; start: string; end: string;
  windowed: boolean; idle: boolean; timezone: string; provider: string; status: string; paused: boolean;
  integrations?: Bindings;
  integration_reasons?: Bindings;
  pending_consent?: boolean;
  semantic_removed?: boolean;
  reasoning_unavailable?: string;
};

function GoogleDisclosure() {
  return <>Dreaming’s use and transfer of Google data follows the <a href="https://developers.google.com/terms/api-services-user-data-policy" target="_blank" rel="noreferrer">Google API Services User Data Policy</a>, including Limited Use requirements.</>;
}

function supportedScope(scope: Scope) {
  return Object.keys(scope).every(key => ["frequency", "days", "integrations", "google_reasoning"].includes(key))
    && (scope.google_reasoning === undefined || (scope.google_reasoning === true && hasGoogle(scope)));
}

function hasGoogle(scope: Scope) {
  return Boolean(scope.integrations?.gmail || scope.integrations?.calendar);
}

function googleFields(scopes: Scope[], cloud: boolean) {
  return [
    scopes.some(s => s.integrations?.gmail) && (cloud ? "Gmail Inbox subjects and previews" : "Gmail Inbox subjects"),
    scopes.some(s => s.integrations?.calendar) && (cloud ? "past Google Calendar event titles and dates" : "past Google Calendar event titles"),
  ].filter(Boolean).join(" and ");
}

function sameSources(a: Scope, b: Scope) {
  const first = a.integrations ?? {}, second = b.integrations ?? {};
  return a.google_reasoning === b.google_reasoning && Object.keys(first).length === Object.keys(second).length
    && Object.keys(first).every(id => first[id] === second[id]);
}

function ScopeSources({ number, available, reasons = {}, selected = {}, onChange }: {
  number: number; available: Bindings; reasons?: Bindings; selected?: Bindings; onChange: (next: Bindings) => void;
}) {
  function toggle(id: string, checked: boolean) {
    const next = { ...selected };
    if (checked && available[id]) next[id] = available[id];
    else delete next[id];
    onChange(next);
  }
  return <fieldset className="dream-sources">
    <legend>Optional sources for scope {number}</legend>
    <div className="dream-choices">
      {sources.map(([id, label, detail]) => {
        const checked = !!available[id] && selected[id] === available[id];
        return <label key={id}>
          <input type="checkbox" aria-label={`Scope ${number} ${label}`} checked={checked}
            aria-describedby={reasons[id] ? `dream-reason-${id}` : undefined}
            disabled={!available[id]} onChange={e => toggle(id, e.target.checked)} />
          <span>{label}<small>{available[id] ? detail : reasons[id] ? "Paused" : "Unavailable"}</small></span>
        </label>;
      })}
    </div>
    {Object.keys(selected).map(id => {
      const source = sources.find(([key]) => key === id);
      if (source && available[id] && selected[id] === available[id]) return null;
      const label = source?.[1] ?? "Integration";
      return <div key={id} className="dream-row dream-stale">
        <span>{source && available[id] ? `${label} changed. Select the new connection or remove access.`
          : reasons[id] ? `${label} is paused. Remove access to save your changes.`
          : `${label} is unavailable. Remove access or reconnect in Settings → Integrations and reload.`}</span>
        <button className="dream-link" aria-label={`Remove scope ${number} ${label} access`}
          onClick={() => toggle(id, false)}>Remove access</button>
      </div>;
    })}
  </fieldset>;
}

export function DreamSettings({ active }: { active: boolean }) {
  const [value, setValue] = useState<Settings>();
  const lastSaved = useRef<Settings | undefined>(undefined);
  const [dirty, setDirty] = useState(false);
  const [saving, setSaving] = useState(false);
  const [notice, setNotice] = useState("");
  const [retry, setRetry] = useState(0);
  useEffect(() => {
    if (!active || dirty || saving) return;
    let live = true;
    void daemonRequest<Settings>("get_dream_settings").then(result => {
      if (live) { lastSaved.current = result; setValue(result); }
    }).catch(() => { if (live) { setValue(undefined); setNotice("Dreaming settings unavailable."); } });
    return () => { live = false; };
  }, [active, dirty, retry, saving]);
  function reload() {
    setValue(undefined);
    setNotice("");
    setDirty(false);
    setRetry(n => n + 1);
  }
  if (!value) return <p role="status">{notice || "Loading dreaming settings…"} {notice && <button onClick={reload}>Retry</button>}</p>;
  const { enabled, commitments, scopes, windowed, idle, start, end, timezone, provider, revision, integrations = {} } = value;
  const change = (changes: Partial<Settings>) => {
    setValue({ ...value, ...changes });
    setDirty(true);
    setNotice("");
  };
  const edit = (index: number, changes: Partial<Scope>) =>
    change({ scopes: scopes.map((item, i) => i === index ? { ...item, ...changes } : item) });
  const invalid = !enabled ? "" : !provider ? "Choose an OpenAI Codex model before enabling dreaming."
    : windowed && (!start || !end || start === end) ? "Choose different start and end times."
    : !scopes.length ? "Add a scope."
    : !scopes.every(supportedScope) ? "These settings use an unsupported review. Update Alphonse and reload before saving."
    : value.reasoning_unavailable && scopes.some(s => s.google_reasoning)
      ? "Turn off Codex analysis or restore access before saving."
    : scopes.some(s => Object.entries(s.integrations ?? {}).some(([id, binding]) =>
      !sources.some(([key]) => key === id) || !binding || integrations[id] !== binding))
      ? "Review the changed or unavailable connections before saving."
    : new Set(scopes.map(s => s.frequency + s.days)).size !== scopes.length ? "Two scopes are identical. Change or remove one." : "";
  async function save() {
    setSaving(true);
    try {
      const requested = enabled ? scopes : scopes.map(({ frequency, days }) => ({ frequency, days }));
      const result = await daemonRequest<Settings>("set_dream_settings", {
        enabled, scopes: requested, windowed, idle, start, end, revision, provider,
        commitments: Boolean(enabled && commitments),
      });
      if (result.enabled !== enabled || Boolean(result.commitments) !== Boolean(enabled && commitments)
        || result.scopes.length !== requested.length || requested.some((scope, i) => {
          const saved = result.scopes[i];
          return saved.frequency !== scope.frequency || saved.days !== scope.days || !sameSources(scope, saved);
        })) throw new Error();
      lastSaved.current = result;
      setValue(result);
      setDirty(false);
      setNotice(result.pending_consent ? "" : "Dreaming settings saved.");
    } catch {
      setNotice("Couldn’t confirm the save. Reload to check the provider, connections and settings.");
    } finally { setSaving(false); }
  }
  return <fieldset className="dream" disabled={saving} aria-label="Dreaming settings">
    <section className="dream-row">
      <MoonStar aria-hidden="true" className="dream-moon" />
      <div><h2>Allow dreaming</h2>
        <p>By enabling this, you let Alphonse send excerpts of your private messages and related memories to <strong>{provider || "the configured provider"}</strong> for review. Only you see the suggestions.</p>
      </div>
      <label>{enabled ? "On" : "Off"} <input aria-label="Allow dreaming" type="checkbox" role="switch" checked={enabled} onChange={e => change(e.target.checked ? { enabled: true } : { ...lastSaved.current, enabled: false })} /></label>
    </section>
    {value.semantic_removed && <p role="status" className="dream-summary">
      <strong>Dreaming is paused.</strong> Alphonse cleared Google access in scopes that used the retired analysis option.
      To see match counts, select Gmail or Google Calendar again. Scopes without integrations can include private Telegram messages.
      Review and save your schedule to resume. Approve any selected sources in Conversation.
    </p>}
    {enabled && <>
      <section>
        <div className="dream-row"><h2>Dream scopes</h2><small>{scopes.length} of 3</small></div>
        <label className="dream-rule"><input type="checkbox" checked={value.commitments === true}
          onChange={e => change({ commitments: e.target.checked })}/>Include missed and at-risk commitments</label>
        <p>Share dates, channels and failure categories with {provider || "the configured provider"} to spot patterns.
          These summaries omit names and message text. Alphonse can suggest a change here. You decide whether to act.
          Local warnings work even with Dreaming off.</p>
        <p className="dream-disclosure">Choose how often to review and how far back to look. Alphonse uses private Desktop messages and related memories to decide which sources to check. Scopes without integrations can also include private Telegram messages. Access is read-only. Save and approve scheduled access in Conversation.</p>
        {(integrations.gmail || integrations.calendar) && <GooglePrivacy dreaming />}
        {(integrations.gmail || integrations.calendar) && <p><strong>Google</strong> · By default Alphonse checks Inbox subjects and past event titles on this device.
          Only counts and review coverage appear in suggestions unless you approve Codex analysis. <GoogleDisclosure /></p>}
        {integrations.home_assistant && <p><strong>Home Assistant</strong> · Only the count of matching lights currently on and the observation date go to {provider || "the configured provider"}.</p>}
        {sources.some(([id]) => value.integration_reasons?.[id]) && <div className="dream-paused">
          <strong>Paused for Dreaming</strong>
          {sources.map(([id, label]) => value.integration_reasons?.[id] &&
            <p key={id} id={`dream-reason-${id}`}><strong>{label}</strong> · {value.integration_reasons[id]}</p>)}
        </div>}
        {!integrations.home_assistant && !value.integration_reasons?.home_assistant &&
          <p>Connect Home Assistant in Settings → Integrations and reload.</p>}
        {scopes.map((scope, i) => {
          const lookback = scope.days === 1 ? "Past 24 hours" : `Past ${scope.days} days`;
          return <div key={i} className="dream-scope">
            <label>Review<select aria-label={`Scope ${i + 1} frequency`} value={scope.frequency} onChange={e => edit(i, { frequency: e.target.value })}>
              {frequencies.map(f => <option key={f} value={f}>{f[0].toUpperCase() + f.slice(1)}</option>)}
            </select></label>
            <div className="dream-scale">
              <strong>{lookback}</strong>
              <input aria-label={`Scope ${i + 1} lookback`} type="range" min={0} max={days.length - 1} value={days.indexOf(scope.days)}
                aria-valuetext={lookback} onChange={e => edit(i, { days: days[Number(e.target.value)] })} />
              <div aria-hidden="true">{days.map(day => <span key={day}>{day}d</span>)}</div>
            </div>
            {scopes.length > 1 && <button aria-label={`Remove scope ${i + 1}`} className="dream-link" onClick={() => change({ scopes: scopes.filter((_, j) => j !== i) })}>Remove</button>}
            <ScopeSources number={i + 1} available={integrations} reasons={value.integration_reasons} selected={scope.integrations}
              onChange={selected => edit(i, { integrations: selected,
                google_reasoning: selected.gmail || selected.calendar ? scope.google_reasoning : undefined })} />
            {hasGoogle(scope) && <div className="dream-analysis">
              <label><input type="checkbox" aria-label={`Scope ${i + 1} Analyze Google records with Codex`}
                aria-describedby={`dream-analysis-${i}`} checked={!!scope.google_reasoning}
                disabled={!!value.reasoning_unavailable && !scope.google_reasoning}
                onChange={e => edit(i, { google_reasoning: e.target.checked ? true : undefined })} />
                <strong>Analyze Google records with Codex</strong></label>
              <p id={`dream-analysis-${i}`}>{value.reasoning_unavailable ||
                `After approval, Alphonse can send ${googleFields([scope], true)} to OpenAI using your ChatGPT plan to find connections and suggest follow-ups.`}</p>
            </div>}
          </div>;
        })}
        {scopes.length < 3 && <button onClick={() => {
          const index = frequencies.findIndex(f => !scopes.some(item => item.frequency === f));
          change({ scopes: [...scopes, { frequency: frequencies[index], days: index === 2 ? 90 : days[index] }] });
        }}>+ Add scope</button>}
      </section>
      <section>
        <h2>When can Alphonse dream?</h2>
        <label className="dream-rule"><input type="checkbox" checked={windowed} onChange={e => change({ windowed: e.target.checked, start: start || lastSaved.current!.start, end: end || lastSaved.current!.end })}/>Only during these hours · {timezone}</label>
        {windowed && <div className="dream-hours">
          <label>From <input type="time" value={start} onChange={e => change({ start: e.target.value })}/></label>
          <label>Until <input type="time" value={end} onChange={e => change({ end: e.target.value })}/></label>
        </div>}
        <label className="dream-rule"><input type="checkbox" checked={idle} onChange={e => change({ idle: e.target.checked })}/>Only while idle</label>
        <p>Pause when someone needs Alphonse or foreground work is waiting.</p>
        {!invalid && <p className="dream-summary" aria-live="polite">Reviews can run {windowed ? `from ${start} to ${end}${end < start ? " the next day" : ""}` : "at any time"}{idle ? ", while Alphonse is idle." : ", even during other work."}</p>}
      </section>
    </>}
    {(dirty || value.paused) && <p>Saving resets existing suggestions and dismissals.{!enabled && " Turning off Dreaming also clears access to optional sources."}</p>}
    <div className="dream-row">
      <small role="status">{invalid || notice || (dirty ? "Unsaved changes" : value.pending_consent
        ? "Saved. Open Conversation to approve scheduled access to your sources." : value.status)}</small>
      {(dirty || invalid) && <button className="dream-link" onClick={reload}>Reload</button>}
      <button className="dream-primary" disabled={!!invalid || (!dirty && !value.paused)} onClick={() => void save()}>{saving ? "Saving…" : "Save changes"}</button>
    </div>
  </fieldset>;
}

type Offer = { id: string; title: string; reason: string; draft?: string; private_only?: true; sources: { date: string; text: string; source?: string }[] };
type Consent = {
  revision: number; provider: string; scopes: Scope[]; google_accounts?: Bindings;
  start?: string; end?: string; windowed?: boolean; idle?: boolean; timezone?: string;
};

function DreamConsent({ consent, onRefresh }: { consent: Consent; onRefresh: (approve?: boolean) => void }) {
  const [homeConfirmed, setHomeConfirmed] = useState(false);
  const [googleConfirmed, setGoogleConfirmed] = useState(false);
  const [cloudConfirmed, setCloudConfirmed] = useState(false);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState(false);
  const scopes = consent.scopes.filter(s => Object.keys(s.integrations ?? {}).length);
  const selected = new Set(scopes.flatMap(s => Object.keys(s.integrations!)));
  const home = selected.has("home_assistant");
  const google = selected.has("gmail") || selected.has("calendar");
  const counts = scopes.filter(s => hasGoogle(s) && !s.google_reasoning);
  const analysis = scopes.filter(s => s.google_reasoning);
  const local = counts.length > 0, cloud = analysis.length > 0;
  const supported = consent.scopes.every(supportedScope) && selected.size > 0 && [...selected].every(id => ["home_assistant", "gmail", "calendar"].includes(id));
  const confirmed = (!home || homeConfirmed) && (!local || googleConfirmed) && (!cloud || cloudConfirmed);
  const details = [counts.some(s => s.integrations?.gmail) && "message previews", counts.some(s => s.integrations?.calendar) && "event details"].filter(Boolean);
  async function answer(approve: boolean) {
    setSaving(true);
    try {
      const result = await daemonRequest<{ ok: boolean }>("dream_consent", {
        revision: consent.revision, approve,
        ...(approve && home && { household_permission: homeConfirmed }),
        ...(approve && local && { google_local_only: googleConfirmed }),
        ...(approve && cloud && { google_reasoning: cloudConfirmed }),
      });
      if (result.ok !== true) throw new Error();
      onRefresh(approve);
    } catch {
      setSaving(false);
      setError(true);
    }
  }
  return <section className="dream-consent" aria-label="Review Dreaming access">
    <h2>Allow scheduled reviews of these sources?</h2>
    <p>Alphonse uses <strong>{consent.provider}</strong> to review private Desktop messages and related memories and decide what to check.
      He can suggest help here. He can’t make changes or send messages during a review.</p>
    {cloud && consent.windowed !== undefined && <p>Reviews can run {consent.windowed
      ? `from ${consent.start} to ${consent.end} (${consent.timezone})` : "at any time"}{consent.idle ? ", only while idle." : ", even during other work."}</p>}
    <ul>{scopes.map(s => <li key={s.frequency + s.days}>
      <strong>{s.frequency[0].toUpperCase() + s.frequency.slice(1)} · {s.days === 1 ? "Past 24 hours" : `Past ${s.days} days`}</strong>
      <br/>{sources.filter(([id]) => s.integrations?.[id]).map(([, label]) => label).join(", ")}
      {hasGoogle(s) && <strong> · Google {s.google_reasoning ? "analysis with Codex" : "counts only"}</strong>}
    </li>)}</ul>
    {supported && <>
      {google && <p>Access is limited to {[
        selected.has("gmail") && (consent.google_accounts?.gmail ? `the Inbox for ${consent.google_accounts.gmail}` : "your connected private Inbox"),
        selected.has("calendar") && (consent.google_accounts?.calendar ? `the approved calendar ${consent.google_accounts.calendar}` : "your one approved calendar")
      ].filter(Boolean).join(" and ")}. <GoogleDisclosure /></p>}
      {local && <p><strong>Counts only</strong> · Alphonse checks {googleFields(counts, false)} on this device.
        Google may also return {details.join(" and ")}. Only counts and review coverage appear in your private suggestions.
        Alphonse sends no Google results to the model for these checks.</p>}
      {cloud && <p><strong>Codex analysis</strong> · Alphonse can send {googleFields(analysis, true)} to OpenAI
        to find connections and suggest follow-ups. This can include unrelated records across the entire selected period. These reviews use your ChatGPT plan.
        OpenAI’s privacy and retention policies apply. Stopping reviews cannot recall data already sent.</p>}
      {home && <p>Alphonse checks current Home Assistant states on this device. Only the count of matching lights on and the observation date go to <strong>{consent.provider}</strong> for processing outside your home. Device names stay here.</p>}
      <p>Local suggestions expire after 24 hours. Alphonse clears them on the next check.
        {local && " Alphonse keeps Google counts in memory only."}
        {cloud && " Codex may use temporary files. Alphonse doesn’t save Google insights as lasting memories."}
        {google && " In Alphonse, only you see Google results. Dismissal, loss of access or restarting Alphonse clears them."}
        {" "}To stop checks, deselect sources in Settings → Dreaming and save. Declining clears the selected sources.</p>
      {local && <label className="dream-rule"><input type="checkbox" checked={googleConfirmed} disabled={saving}
        onChange={e => setGoogleConfirmed(e.target.checked)} />I allow scheduled, read-only checks of {googleFields(counts, false)} on this device ({counts.map(s => s.frequency).join(", ")}).</label>}
      {cloud && <label className="dream-rule"><input type="checkbox" checked={cloudConfirmed} disabled={saving}
        onChange={e => setCloudConfirmed(e.target.checked)} />I allow Alphonse to send {googleFields(analysis, true)} to {consent.provider} for scheduled analysis until I revoke access ({analysis.map(s => s.frequency).join(", ")}).
        I have turned off model training in ChatGPT and won’t submit feedback on these reviews.</label>}
      {home && <label className="dream-rule"><input type="checkbox" checked={homeConfirmed} disabled={saving}
        onChange={e => setHomeConfirmed(e.target.checked)} />I have household permission to share light counts with {consent.provider} for scheduled reviews ({scopes.filter(s => s.integrations?.home_assistant).map(s => s.frequency).join(", ")}).</label>}
    </>}
    {!supported && <p role="alert">Review unsupported sources in Settings → Dreaming.</p>}
    {error && <p role="alert">Couldn’t confirm your choice. Refresh and check the settings before trying again.
      <button className="dream-link" onClick={() => onRefresh()}>Refresh</button></p>}
    <div className="dream-actions">
      <button className="dream-primary" disabled={saving || error || !supported || !confirmed}
        onClick={() => void answer(true)}>Allow scheduled reviews</button>
      <button disabled={saving || error} onClick={() => void answer(false)}>Decline</button>
    </div>
  </section>;
}
export async function dreamAction(id: string, action: "draft" | "validate" | "dismiss" | "undo") {
  const result = await daemonRequest<{ ok: boolean }>("dream_suggestion", { id, action });
  if (result.ok !== true) throw new Error("Suggestion unavailable.");
}

export function DreamSuggestions({ draftId, onDraft, onWithdraw, blocked }: {
  draftId?: string; onDraft: (id: string, draft: string) => void; onWithdraw: () => void; blocked: boolean;
}) {
  const [items, setItems] = useState<Offer[]>([]);
  const [consent, setConsent] = useState<Consent>();
  const [decision, setDecision] = useState("");
  const [dismissed, setDismissed] = useState("");
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState("");
  const [refresh, setRefresh] = useState(0);
  const latest = useRef({ blocked, onDraft, onWithdraw, draftId });
  latest.current = { blocked, onDraft, onWithdraw, draftId };
  const mounted = useRef(false);
  useEffect(() => {
    mounted.current = true;
    return () => { mounted.current = false; };
  }, []);
  useEffect(() => {
    if (busy) return;
    let sequence = 0;
    async function check() {
      const current = ++sequence;
      try {
        const result = await daemonRequest<{ items: Offer[]; consent?: Consent }>("list_dream_suggestions");
        if (current !== sequence) return;
        const list = result.items.filter(item => item.id && item.title && item.reason && item.sources?.length
          && (item.private_only === true ? !item.draft : !("private_only" in item) && item.draft));
        setItems(list);
        setConsent(result.consent);
        if (latest.current.draftId && !list.some(item => !item.private_only && item.id === latest.current.draftId)) latest.current.onWithdraw();
      } catch {
        if (current === sequence) {
          setItems([]);
          setConsent(undefined);
          if (latest.current.draftId) latest.current.onWithdraw();
        }
      }
    }
    void check();
    const timer = window.setInterval(check, 30000);
    window.addEventListener("focus", check);
    return () => { sequence++; window.clearInterval(timer); window.removeEventListener("focus", check); };
  }, [busy, refresh, draftId]);
  async function act(id: string, action: "dismiss" | "undo" | "draft", draft = "") {
    setBusy(true);
    setNotice("");
    try {
      await dreamAction(id, action);
      if (!mounted.current) return;
      if (action === "draft") {
        if (!latest.current.blocked && draft.trim() && !draft.trim().startsWith("/")) latest.current.onDraft(id, draft);
        else setNotice("Couldn’t open this request. Check your message box and try again.");
      } else {
        setItems(previous => previous.filter(item => item.id !== id));
        setDismissed(action === "dismiss" && !items.some(item => item.id === id && item.private_only) ? id : "");
      }
    } catch {
      setItems([]);
      setNotice("Couldn’t confirm this suggestion. Check its availability again.");
    } finally { setBusy(false); }
  }
  if (!items.length && !dismissed && !notice && !consent && !decision) return null;
  return <aside className="dream" aria-label="Private suggestions">
    <div className="dream-row"><h2>Suggestions</h2><span className="badge success">Only you</span></div>
    {consent && <DreamConsent consent={consent} key={JSON.stringify(consent)} onRefresh={approved => {
      setDecision(approved === undefined ? "" : approved ? "Scheduled source access approved." : "Optional sources cleared.");
      setConsent(undefined);
      setRefresh(n => n + 1);
    }} />}
    {decision && !consent && <section className="dream-row"><p role="status">{decision}</p>
      <button className="dream-link" onClick={() => setDecision("")}>Close</button></section>}
    {notice && <p role="alert">{notice} <button onClick={() => { setNotice(""); setRefresh(n => n + 1); }}>Refresh</button></p>}
    {dismissed && <section className="dream-row"><p role="status">Suggestion dismissed.</p><button disabled={busy} onClick={() => void act(dismissed, "undo")}>Undo</button></section>}
    {items.map(item => <section key={item.id}>
      <h2>{item.title}</h2>
      <p>{item.reason}</p>
      <details><summary>Why this suggestion?</summary>
        {item.sources.map((source, i) => <p key={i}><strong>
          {item.sources.length > 1 && `Source ${i + 1} · `}{source.source && `${source.source} · `}{source.date}
        </strong><br/>{source.text}</p>)}
      </details>
      {item.private_only ? <>
        <p>Private Google insight · Check the original records before acting. This suggestion expires after 24 hours.</p>
        <button disabled={busy} onClick={() => void act(item.id, "dismiss")}>Dismiss</button>
      </> : draftId === item.id ? <p role="status">Review and edit the request in the message box. Nothing has been sent.</p> : <>
        <div className="dream-actions">
          <button className="dream-primary" disabled={busy || blocked} onClick={() => void act(item.id, "draft", item.draft)}>Draft a request</button>
          <button disabled={busy} onClick={() => void act(item.id, "dismiss")}>Dismiss</button>
        </div>
        {blocked && <small>Finish your current request or clear the message box before drafting.</small>}
      </>}
    </section>)}
  </aside>;
}
