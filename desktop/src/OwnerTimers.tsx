import { useCallback, useEffect, useRef, useState, type FormEvent } from "react";
import { createPortal } from "react-dom";
import { Bell, Pause, Play, Plus, SkipForward, Square, Timer, Volume2, VolumeX, X } from "lucide-react";
import { daemonRequest, playAlertSound } from "./api";
import { duration } from "./ownerReminderTime";
import { ReminderWidget } from "./ReminderWidget";
import { ReminderSchedule } from "./ReminderSchedule";
import type { DesktopNotificationPreferences } from "./desktopNotifications";
import "./owner-timers.css";

export type TimerSession = {
  id: string; title: string; status: "running" | "paused" | "elapsed" | "cancelled";
  revision: number; round: number; repeats: number; phase_label: string; next_label: string | null;
  phase_remaining_ms: number; duration_ms: number; remaining_ms: number;
  missed_cues: number; uncertain_cues: number; clock_uncertain: boolean;
};
export type TimerCue = {
  session_id: string; revision: number; title: string; sequence: number; round: number;
  label: string; next_label: string | null; kind: "phase" | "elapsed"; expires_at_ms: number;
};
type TimerList = { sessions: TimerSession[]; cues: TimerCue[]; listening?: boolean };
type Phase = { label: string; duration_ms: number };
type Plan = { title: string; phases: Phase[]; repeats: number; omit_last: boolean };

export { duration } from "./ownerReminderTime";

export function planDuration({ phases, repeats, omit_last }: Plan) {
  return phases.reduce((sum, p) => sum + p.duration_ms, 0) * repeats - (omit_last ? phases.at(-1)!.duration_ms : 0);
}

export function presentCue(cue: TimerCue, sessions: TimerSession[], now: number) {
  if (!(cue.expires_at_ms >= now)) return false;
  const active = sessions.find(row => row.id === cue.session_id);
  return cue.kind === "elapsed" ? !active :
    active?.status === "running" && active.revision === cue.revision;
}

function TimerForm({ start, disabled }: { start: (plan: Plan) => void; disabled: boolean }) {
  const [phases, setPhases] = useState([1]);
  const sequence = useRef(1);
  const [total, setTotal] = useState(25 * 60000);
  function plan(form: HTMLFormElement): Plan {
    const data = new FormData(form);
    const title = String(data.get("title")).trim() || "Timer";
    return { title, phases: phases.map((id, i) => ({
      label: String(data.get("phase" + id) || "").trim() || (phases.length === 1 ? title : "Step " + (i + 1)),
      duration_ms: Number(data.get("minutes" + id)) * 60000 + Number(data.get("seconds" + id)) * 1000,
    })), repeats: Number(data.get("rounds")), omit_last: data.has("omit") };
  }
  const form = useRef<HTMLFormElement>(null);
  useEffect(() => { if (form.current) setTotal(planDuration(plan(form.current))); }, [phases]);
  const submit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const data = plan(event.currentTarget);
    if (data.phases.some(p => p.duration_ms <= 0) || !Number.isSafeInteger(planDuration(data))) {
      setTotal(0);
      return;
    }
    start(data);
  };
  return <form className="time-form" ref={form} onSubmit={submit}
    onChange={e => setTotal(planDuration(plan(e.currentTarget)))}>
    <label>Timer name<input name="title" placeholder="Timer" maxLength={100} /></label>
    {phases.map((id, i) => <div className="time-step" key={id}>
      {phases.length > 1 && <label>Step {i + 1}<input name={"phase" + id} placeholder={"Step " + (i + 1)} required maxLength={100} /></label>}
      <label>Minutes<input name={"minutes" + id} type="number" min="0" defaultValue={id === 1 ? 25 : 1} required /></label>
      <label>Seconds<input name={"seconds" + id} type="number" min="0" max="59" defaultValue="0" required /></label>
      {phases.length > 1 && <button type="button" aria-label={"Remove step " + (i + 1)}
        onClick={() => setPhases(phases.filter(step => step !== id))}><X /></button>}
    </div>)}
    <div className="time-row">
      <button type="button" onClick={() => setPhases([...phases, ++sequence.current])}><Plus /> Add step</button>
      <label className="time-rounds">Rounds<input name="rounds" type="number" required min="1" defaultValue="1" /></label>
    </div>
    {phases.length > 1 && <label className="time-check"><input name="omit" type="checkbox" /> Skip the last step on the final round</label>}
    <div className="time-row">
      {total > 0 && Number.isSafeInteger(total) ? <strong>Total · {duration(total)}</strong> :
        <small role="alert">Enter a positive duration for each step.</small>}
      <button className="time-primary" disabled={disabled}><Play /> Start timer</button>
    </div>
  </form>;
}

function TimerCard({ item, disabled, timezone, control }: {
  item: TimerSession; disabled: boolean; timezone: string; control: (action: string) => void;
}) {
  const paused = item.status === "paused";
  const finish = new Date(Date.now() + item.remaining_ms);
  return <article className="time-card" aria-label={item.title}>
    <div className="time-row"><strong>{item.title}</strong><small>{paused ? "Paused" : "Running"}{item.repeats > 1 && " · Round " + item.round + " of " + item.repeats}</small></div>
    <div className="time-clock"><b role="timer">{duration(item.phase_remaining_ms)}</b>
      <div>{item.phase_label !== item.title && <strong>{item.phase_label}</strong>}
        <small>{item.next_label ? "Next · " + item.next_label : "Final step"}</small></div>
    </div>
    <progress value={item.duration_ms - item.remaining_ms} max={item.duration_ms} aria-label="Timer progress" />
    <p>{duration(item.remaining_ms)} left{!paused && " · Ends " + finish.toLocaleString([], {
      timeZone: timezone, ...(item.remaining_ms >= 86400000 ? { dateStyle: "short" } : {}), timeStyle: "medium",
    })}</p>
    {item.clock_uncertain && <p>Clock changed during restart. Check time left before resuming.</p>}
    {(item.missed_cues > 0 || item.uncertain_cues > 0) && <p>{item.missed_cues} missed · {item.uncertain_cues} unconfirmed</p>}
    <div className="time-actions">
      <button type="button" disabled={disabled} onClick={() => control(paused ? "resume" : "pause")}>
        {paused ? <><Play /> Resume</> : <><Pause /> Pause</>}
      </button>
      <button type="button" disabled={disabled} onClick={() => control("extend")}>+1 min</button>
      {item.next_label && <button type="button" disabled={disabled} onClick={() => control("skip")}><SkipForward /> Next</button>}
      <button type="button" className="time-stop" disabled={disabled} onClick={() => control("stop")}><Square /> Stop</button>
    </div>
  </article>;
}

type WatchState = "active" | "missing" | "checking" | "unverified" | "elapsed";

// App keys the panel by owner. Keep only opaque session IDs in the same
// Desktop profile. Every label and outcome comes from owner-checked IPC.
function useTimerWatch(owner: string) {
  const key = "alphonse.desktop.ownerTimers.watch." + owner;
  const watch = useRef(new Map<string, WatchState>()).current;
  const [unverified, setUnverified] = useState(false);
  useEffect(() => {
    try {
      const ids = JSON.parse(localStorage.getItem(key) ?? "[]");
      if (Array.isArray(ids)) for (const id of ids) {
        if (typeof id === "string" && /^[a-f0-9]{32}$/.test(id)) watch.set(id, "active");
      }
    } catch { /* Storage is optional. Live timers still work. */ }
  }, [key, watch]);

  const track = useCallback((id: string, state?: WatchState) => {
    const prior = watch.get(id);
    if (prior === state) return;
    if (state) watch.set(id, state);
    else watch.delete(id);
    if (prior === "unverified" || state === "unverified") {
      setUnverified([...watch.values()].includes("unverified"));
    }
    if (prior && state) return;
    try {
      if (watch.size) localStorage.setItem(key, JSON.stringify([...watch.keys()]));
      else localStorage.removeItem(key);
    } catch { /* In-memory recovery remains available. */ }
  }, [key, watch]);
  return {watch, track, unverified};
}

export function OwnerTimers({ connected, timezone, preferences, owner, pendingRef, widgetTarget, onConversation }: {
  widgetTarget?: HTMLDivElement | null;
  onConversation?: (originAt: string) => void;
  pendingRef?: React.Ref<HTMLDivElement>;
  connected: boolean; timezone: string; preferences: DesktopNotificationPreferences; owner: string;
}) {
  const [sessions, setSessions] = useState<TimerSession[]>([]);
  const [open, setOpen] = useState(false);
  const [adding, setAdding] = useState(false);
  const [tab, setTab] = useState<"timers" | "reminders">("timers");
  const [busy, setBusy] = useState(false);
  const [offline, setOffline] = useState(false);
  const [notice, setNotice] = useState("");
  const [alerts, setAlerts] = useState<TimerCue[]>([]);
  const [missed, setMissed] = useState<TimerSession[]>([]);
  const {watch, track, unverified} = useTimerWatch(owner);
  const [muted, setMuted] = useState(false);
  const [soundError, setSoundError] = useState(false);
  const dialog = useRef<HTMLDialogElement>(null);
  const launcher = useRef<HTMLButtonElement>(null);
  const sound = useRef("");
  const enabled = preferences.enabled && preferences.sound;
  sound.current = enabled && !muted ? preferences.soundFile : "off";
  const refresh = useRef(() => {});
  const alive = useRef(0);
  const changing = useRef(false);
  const generation = useRef(0);
  const changedDuringRead = useRef(new Set<string>());
  const retry = useRef<{ key: string; request_id: string } | undefined>(undefined);
  useEffect(() => {
    if (!open) return;
    const current = dialog.current!;
    current.showModal();
    return () => {
      current.close();
      launcher.current?.focus();
    };
  }, [open]);

  useEffect(() => {
    const run = ++alive.current;
    if (!connected) {
      setSessions([]);
      setAlerts([]);
      setMissed([]);
      setBusy(false);
      changing.current = false;
      return;
    }
    let checking = false;
    let previous: TimerSession[] = [];
    const checkEnd = async (id: string) => {
      track(id, "checking");
      try {
        const { session } = await daemonRequest<{session: TimerSession}>("owner_timer_get", {session_id: id});
        if (run !== alive.current || watch.get(id) !== "checking") return;
        if (session.id !== id || !["cancelled", "elapsed"].includes(session.status)) throw Error();
        track(id, session.status === "elapsed" ? "elapsed" : undefined);
        if (session.status === "elapsed") setMissed(old => [...old, session]);
      } catch {
        if (run === alive.current && watch.get(id) === "checking") {
          track(id, "unverified");
        }
      }
    };
    let timer: number;
    const read = async () => {
      if (checking || changing.current) return;
      checking = true;
      clearTimeout(timer);
      changedDuringRead.current.clear();
      const ticket = generation.current;
      let delay = 2000;
      try {
        const idle = ![...watch.values()].includes("missing") && !previous.some(item => item.status === "running");
        const result = await daemonRequest<TimerList>("owner_timer_list", idle ? {wait_if_idle:true} : {});
        if (run !== alive.current) return;
        if (!Array.isArray(result.sessions) || !Array.isArray(result.cues)) throw Error();
        // Cues are consumed once. A concurrent command invalidates the snapshot
        // but must not swallow alerts belonging to another session.
        for (const cue of result.cues) {
          if (changedDuringRead.current.has(cue.session_id)) continue;
          if (!presentCue(cue, result.sessions, Date.now())) {
            setNotice("A cue was late or superseded and was skipped.");
            continue;
          }
          if (cue.kind === "elapsed") {
            track(cue.session_id);
            setMissed(old => old.filter(item => item.id !== cue.session_id));
          }
          setAlerts(previous => [...previous.filter(a => a.session_id !== cue.session_id), cue]);
          if (sound.current !== "off") void playAlertSound(sound.current).catch(() => setSoundError(true));
        }
        if (ticket !== generation.current) return;
        setSessions(result.sessions);
        setAlerts(old => old.filter(cue => cue.kind === "elapsed" || result.sessions.some(
          item => item.id === cue.session_id && item.status === "running" && item.revision === cue.revision)));
        setOffline(false);
        if (result.listening && !result.sessions.some(s => s.status === "running")) delay = 50;
        // Sample close to each boundary to stay inside the daemon's 250 ms
        // grace. No per-second notifications or high-frequency idle reads.
        for (const s of result.sessions) if (s.status === "running") {
          delay = Math.min(delay, 500, Math.max(60, s.phase_remaining_ms - 100));
        }
        // The projected session may cross a boundary just before the worker
        // enqueues its cue. Check again within grace even after a final step.
        if (previous.some(s => s.status === "running" &&
          !result.sessions.some(row => row.id === s.id && row.revision === s.revision))) delay = 60;
        const active = new Set(result.sessions.map(s => s.id));
        for (const id of active) track(id, "active");
        for (const [id, state] of watch) {
          if (active.has(id) || (state !== "active" && state !== "missing")) continue;
          // Allow the worker a second poll to enqueue a normal final cue.
          if (state === "missing") void checkEnd(id);
          else {
            track(id, "missing");
            delay = 60;
          }
        }
        previous = result.sessions;
      } catch {
        if (run === alive.current && ticket === generation.current) {
          setOffline(true);
          setSessions([]);
          setAlerts([]);
          setMissed([]);
          for (const id of watch.keys()) track(id, "active");
        }
      } finally {
        checking = false;
        if (run === alive.current) timer = window.setTimeout(read, ticket === generation.current ? delay : 0);
      }
    };
    refresh.current = () => void read();
    void read();
    window.addEventListener("focus", refresh.current);
    return () => {
      ++alive.current;
      for (const id of watch.keys()) track(id, "active");
      window.removeEventListener("focus", refresh.current);
      refresh.current = () => {};
      clearTimeout(timer);
    };
  }, [connected, watch, track]);

  const send = async (method: string, values: Record<string, unknown>) => {
    if (changing.current || !connected || offline) return;
    changing.current = true;
    const run = alive.current;
    ++generation.current;
    if (typeof values.session_id === "string") changedDuringRead.current.add(values.session_id);
    setBusy(true);
    setNotice("");
    const key = JSON.stringify([method, values]);
    const request_id = retry.current?.key === key ? retry.current.request_id : crypto.randomUUID().replaceAll("-", "");
    retry.current = {key, request_id};
    try {
      const { session } = await daemonRequest<{ session: TimerSession }>(method, { ...values, request_id });
      if (run !== alive.current) return;
      if (!session?.id || !session.status) throw Error();
      retry.current = undefined;
      track(session.id, session.status === "running" || session.status === "paused" ? "active" : undefined);
      setAlerts(current => current.filter(a => a.session_id !== session.id));
      setAdding(false);
      setSessions(current => {
        const others = current.filter(s => s.id !== session.id);
        return session.status === "running" || session.status === "paused" ? [session, ...others] : others;
      });
      if (session.status === "cancelled") setNotice(session.title + " stopped.");
      if (session.status === "elapsed") setNotice(session.title + " has elapsed.");
    } catch {
      if (run === alive.current) setNotice("Change unconfirmed. Check current timers before retrying.");
    } finally {
      if (run === alive.current) {
        changing.current = false;
        setBusy(false);
        refresh.current();
      }
    }
  };

  const next = sessions.find(s => s.status === "running") || sessions[0];
  const alertsView = alerts.length > 0 && <div className="time-alert" role="status">
    {alerts.map(cue => <div className="time-row" key={cue.session_id}>
      <div><strong>{cue.title}</strong><p>{cue.kind === "elapsed" ? "Time elapsed" : "Now · " + cue.next_label + " · Cue " + cue.sequence}</p></div>
      <button onClick={() => setAlerts(current => current.filter(a => a !== cue))} aria-label={"Dismiss cue for " + cue.title}><X /></button>
    </div>)}
  </div>;
  const unavailable = offline || !connected;
  return <>
    <button ref={launcher} className="time-launch" aria-label="Reminders & timers" title="Reminders & timers"
      aria-haspopup="dialog" onClick={() => { setOpen(true); refresh.current(); }}>
      <Timer /><span>Reminders &amp; timers</span>
      {next && <small aria-hidden="true">{next.status === "paused" ? "Paused" : duration(next.phase_remaining_ms)}</small>}
    </button>
    {widgetTarget && connected && !open && createPortal(
      <ReminderWidget owner={owner} timezone={timezone} sessions={sessions} onConversation={onConversation}
        manage={section => { setTab(section); setOpen(true); refresh.current(); }} />,
      widgetTarget)}
    {createPortal(open ? <dialog className="time-panel" ref={dialog} aria-labelledby="timer-heading" onCancel={() => setOpen(false)}>
      <header className="time-row"><h2 id="timer-heading">Reminders &amp; timers</h2>
        <button aria-label="Close reminders and timers" onClick={() => setOpen(false)}><X /></button></header>
      <div className="time-tabs">
        <button aria-pressed={tab === "timers"} onClick={() => setTab("timers")}><Timer /> Timers{sessions.length ? " · " + sessions.length : ""}</button>
        <button aria-pressed={tab === "reminders"} onClick={() => setTab("reminders")}><Bell /> Reminders</button>
      </div>
      {alertsView}
      {!connected && <p role="alert">Disconnected. Timers may still be running. Controls and alerts need Desktop to reconnect.</p>}
      {tab === "timers" ? <>
        {offline && connected && <p role="alert">Timers unavailable. The last state may have changed. <button onClick={() => refresh.current()}>Retry</button></p>}
        {notice && <p role="status">{notice}</p>}
        {unverified && !unavailable && <div className="time-row" role="alert">
          <div>Could not verify how a timer ended.</div>
          <button onClick={() => {
            for (const [id, state] of watch) if (state === "unverified") track(id, "missing");
            refresh.current();
          }}>Check again</button>
          <button aria-label="Dismiss unverified timer checks" onClick={() => {
            for (const [id, state] of watch) if (state === "unverified") track(id);
          }}><X /></button>
        </div>}
        {missed.map(s => <div key={s.id} className="time-row" role="status">
          <div><strong>{s.title}</strong><p>Time elapsed. No final cue was shown here.</p></div>
          <button aria-label={"Dismiss update for " + s.title}
            onClick={() => { track(s.id); setMissed(old => old.filter(item => item.id !== s.id)); }}><X /></button>
        </div>)}
        {sessions.map(s => <TimerCard key={s.id} item={s} timezone={timezone} disabled={busy || unavailable}
          control={action => void send("owner_timer_control", { session_id: s.id, action,
            ...(action === "extend" ? { extra_ms: 60000 } : {}), ...(action === "stop" ? {} : { expected_revision: s.revision }) })} />)}
        {!!sessions.length && <button onClick={() => setAdding(!adding)}>{adding ? "Cancel new timer" : <><Plus /> New timer</>}</button>}
        {(adding || !sessions.length) && <TimerForm disabled={busy || unavailable} start={plan => void send("owner_timer_start", plan)} />}
        <div className="time-sound">
          <button disabled={!enabled} aria-pressed={enabled && !muted} onClick={() => { setMuted(!muted); setSoundError(false); }}>
            {enabled && !muted ? <Volume2 /> : <VolumeX />} {enabled ? muted ? "Sound off" : "Sound on" : "Muted in Settings"}
          </button>
          <small>Visual cues appear here on this Desktop. Keep it open and awake. Sleep, closing Desktop or muting the device can prevent alerts.</small>
        </div>
        {soundError && <p role="alert">Sound failed. Watch for visual cues.</p>}
      </> : connected && <><div className="time-recovery" ref={pendingRef} /><ReminderWidget owner={owner} timezone={timezone}
        onConversation={onConversation && (at => { setOpen(false); onConversation(at); })} />
        <ReminderSchedule timezone={timezone} owner={owner} /></>}
    </dialog> : alertsView && <div className="time-floating">{alertsView}</div>, document.body)}
  </>;
}
