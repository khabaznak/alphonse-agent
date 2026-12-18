import { useEffect, useRef, useState } from "react";
import { MoonStar } from "lucide-react";
import { daemonRequest } from "./api";
import "./dreaming.css";

const frequencies = ["daily", "weekly", "monthly", "quarterly", "yearly"];
const days = [1, 7, 30, 90, 365];
type Scope = { frequency: string; days: number };
type Settings = {
  commitments?: boolean; revision: number; enabled: boolean; scopes: Scope[]; start: string; end: string;
  windowed: boolean; idle: boolean; timezone: string; provider: string; status: string; paused: boolean;
};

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
  const { enabled, commitments, scopes, windowed, idle, start, end, timezone, provider, revision } = value;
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
    : new Set(scopes.map(s => s.frequency + s.days)).size !== scopes.length ? "Two scopes are identical. Change or remove one." : "";
  async function save() {
    setSaving(true);
    try {
      const result = await daemonRequest<Settings>("set_dream_settings", {
        enabled, scopes, windowed, idle, start, end, revision, provider,
        commitments: Boolean(enabled && commitments),
      });
      if (result.enabled !== enabled || Boolean(result.commitments) !== Boolean(enabled && commitments)) throw new Error();
      lastSaved.current = result;
      setValue(result);
      setDirty(false);
      setNotice("Dreaming settings saved.");
    } catch {
      setNotice("Couldn’t confirm the save. Reload to check the provider and current settings.");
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
    {enabled && <>
      <section>
        <div className="dream-row"><h2>Dream scopes</h2><small>{scopes.length} of 3</small></div>
        <label className="dream-rule"><input type="checkbox" checked={value.commitments === true}
          onChange={e => change({ commitments: e.target.checked })}/>Include missed and at-risk commitments</label>
        <p>Share dates, channels and failure categories with {provider || "the configured provider"} to spot patterns.
          These summaries omit names and message text. Alphonse can suggest a change here. You decide whether to act.
          Local warnings work even with Dreaming off.</p>
        <p>Choose how often to review and how far back to look.</p>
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
    {(dirty || value.paused) && <p>Saving resets existing suggestions and dismissals.</p>}
    <div className="dream-row">
      <small role="status">{invalid || notice || (dirty ? "Unsaved changes" : value.status)}</small>
      {dirty && <button className="dream-link" onClick={reload}>Reload</button>}
      <button className="dream-primary" disabled={!!invalid || (!dirty && !value.paused)} onClick={() => void save()}>{saving ? "Saving…" : "Save changes"}</button>
    </div>
  </fieldset>;
}

type Offer = { id: string; title: string; reason: string; draft: string; sources: { date: string; text: string }[] };
export async function dreamAction(id: string, action: "draft" | "validate" | "dismiss" | "undo") {
  const result = await daemonRequest<{ ok: boolean }>("dream_suggestion", { id, action });
  if (result.ok !== true) throw new Error("Suggestion unavailable.");
}

export function DreamSuggestions({ draftId, onDraft, onWithdraw, blocked }: {
  draftId?: string; onDraft: (id: string, draft: string) => void; onWithdraw: () => void; blocked: boolean;
}) {
  const [items, setItems] = useState<Offer[]>([]);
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
        const result = await daemonRequest<{ items: Offer[] }>("list_dream_suggestions");
        if (current !== sequence) return;
        const list = result.items.filter(item => item.id && item.title && item.reason && item.draft && item.sources?.length);
        setItems(list);
        if (latest.current.draftId && !list.some(item => item.id === latest.current.draftId)) latest.current.onWithdraw();
      } catch {
        if (current === sequence) setItems([]);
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
        setDismissed(action === "dismiss" ? id : "");
      }
    } catch {
      setItems([]);
      setNotice("Couldn’t confirm this suggestion. Check its availability again.");
    } finally { setBusy(false); }
  }
  if (!items.length && !dismissed && !notice) return null;
  return <aside className="dream" aria-label="Private suggestions">
    <div className="dream-row"><h2>Suggestions</h2><span className="badge success">Only you</span></div>
    {notice && <p role="alert">{notice} <button onClick={() => { setNotice(""); setRefresh(n => n + 1); }}>Refresh</button></p>}
    {dismissed && <section className="dream-row"><p role="status">Suggestion dismissed.</p><button disabled={busy} onClick={() => void act(dismissed, "undo")}>Undo</button></section>}
    {items.map(item => <section key={item.id}>
      <h2>{item.title}</h2>
      <p>{item.reason}</p>
      <details><summary>Why this suggestion?</summary>
        {item.sources.map((source, i) => <p key={i}><strong>
          {item.sources.length > 1 && `Source ${i + 1} · `}{source.date}
        </strong><br/>{source.text}</p>)}
      </details>
      {draftId === item.id ? <p role="status">Review and edit the request in the message box. Nothing has been sent.</p> : <>
        <div className="dream-actions">
          <button className="dream-primary" disabled={busy || blocked} onClick={() => void act(item.id, "draft", item.draft)}>Draft a request</button>
          <button disabled={busy} onClick={() => void act(item.id, "dismiss")}>Dismiss</button>
        </div>
        {blocked && <small>Finish your current request or clear the message box before drafting.</small>}
      </>}
    </section>)}
  </aside>;
}
