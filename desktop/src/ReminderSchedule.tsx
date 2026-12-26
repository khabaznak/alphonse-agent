import { useCallback, useEffect, useRef, useState } from "react";
import { Plus } from "lucide-react";
import { daemonRequest } from "./api";
import { inspectPendingReminder, readOpenReminders, readPendingReminder, submitPendingReminder } from "./ownerReminderSubmission";
import { useReminderPages } from "./ReminderPages";
import { OwnerReminderGrants } from "./OwnerReminderGrants";

type Reminder = {
  id: string; message: string; due_at: string; state: "pending" | "offered";
  series_id?: string; series_message?: string; weekdays?: number[]; month_day?: number; timezone?: string; local_time?: string; paused?: boolean;
};
const days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];
type Edit = { item?: Reminder; series: boolean };
const deviceZone = Intl.DateTimeFormat().resolvedOptions().timeZone;
type Preview = { due_at: string; timezone: string };

function monthlyLabel(day: number) {
  return day === -1 ? "Last day of every month" : "Day " + day + " of every month";
}

function displayDate(due: string, zone: string) {
  return new Date(due).toLocaleString([], { timeZone: zone, dateStyle: "medium", timeStyle: "short" });
}

function localTime(iso?: string) {
  if (!iso) return "";
  const date = new Date(iso);
  return new Date(date.getTime() - date.getTimezoneOffset() * 60000).toISOString().slice(0, 16);
}

function ReminderForm({ edit, timezone, busy, cancel, save }: {
  edit: Edit; timezone: string; busy: boolean; cancel: () => void;
  save: (series: boolean, fields: Record<string, unknown>) => void;
}) {
  const {item} = edit;
  const [frequency, setFrequency] = useState(!edit.series ? "once" : item?.month_day ? "monthly" : "weekly");
  const series = frequency !== "once";
  const monthly = frequency === "monthly";
  const [day, setDay] = useState(item?.month_day || 0);
  const [time, setTime] = useState(item?.local_time || "07:00");
  const [result, setResult] = useState<{ key: string; value?: Preview }>();
  const [revision, refresh] = useState(0);
  const previewKey = JSON.stringify([item?.id, day, time, revision]);
  const preview = result?.key === previewKey ? result.value : undefined;
  useEffect(() => {
    if (!monthly || !day || !time) return;
    let live = true;
    daemonRequest<Preview>("owner_reminder_monthly_preview", { id: item?.id ?? null, local_time: time, month_day: day })
      .then(value => { if (live) setResult({key: previewKey, value}); })
      .catch(() => { if (live) setResult({key: previewKey}); });
    return () => { live = false; };
  }, [monthly, day, time, item?.id, previewKey]);
  const [weekdays, setDays] = useState(item?.weekdays || [0,1,2,3,4]);
  const [error, setError] = useState("");
  return <form className="time-form" onSubmit={e => {
    e.preventDefault();
    const data = new FormData(e.currentTarget);
    const message = String(data.get("message")).trim();
    if (!message) return setError("Enter a reminder message.");
    if (monthly) {
      if (!preview) return;
      return save(true, { message, weekdays: [], local_time: time, month_day: day, preview });
    }
    if (series) return save(true, { message, weekdays, local_time: data.get("time") });
    const date = new Date(String(data.get("due")));
    if (!(date.getTime() > Date.now()) || localTime(date.toISOString()) !== data.get("due")) return setError("Choose a valid future time.");
    if (date.getTime() > Date.now() + 366 * 86400000) return setError("Choose a time within the next 366 days.");
    save(false, { message, due_at: date.toISOString() });
  }}>
    <h3>{item ? series ? "Edit series" : "Edit this alert" : "New reminder"}</h3>
    <label>Message<input name="message" defaultValue={series ? item?.series_message : item?.message} maxLength={500} required /></label>
    {!item && <label>Repeat<select value={frequency} onChange={e => setFrequency(e.target.value)}>
      <option value="once">Once</option>
      <option value="weekly">Weekly on selected days</option>
      <option value="monthly">Monthly</option>
    </select></label>}
    {series ? <>
      {monthly ? <label>Day of month<select value={day} required onChange={e => setDay(Number(e.target.value))}>
        <option disabled value="0">Choose a day</option>
        <option value="-1">Last day</option>
        {Array.from({length: 31}, (_, i) => <option key={i} value={i+1}>{i+1}</option>)}
      </select></label> : <div className="time-week" role="group" aria-label="Days of week">
        {days.map((day,i) => <button type="button" key={day} aria-pressed={weekdays.includes(i)}
          onClick={() => setDays(weekdays.includes(i) ? weekdays.filter(n => n !== i) : [...weekdays,i].sort())}>{day}</button>)}
      </div>}
      <label>Time · {item?.timezone || timezone}<input required name="time" type="time" value={time} onChange={e => setTime(e.target.value)} /></label>
      {monthly && day > 28 && <p>Months without day {day} are skipped. Choose Last day to include every month.</p>}
      {monthly && !!day && !!time && <div role="status" className="time-row">
        <p>{preview ? <>{item?.paused ? "If resumed now" : "Next on Desktop"} · {displayDate(preview.due_at, preview.timezone)} · {preview.timezone}</> :
          result?.key === previewKey ? "Preview unavailable." : "Checking next date…"}</p>
        <button type="button" disabled={busy} onClick={() => refresh(n => n + 1)}>Recheck</button>
      </div>}
    </> : <label>Date and time · {deviceZone}<input required type="datetime-local" name="due" defaultValue={localTime(item?.due_at)} /></label>}
    {error && <p role="alert">{error}</p>}
    <div className="time-row"><button type="button" disabled={busy} onClick={cancel}>Back</button>
      <button className="time-primary" disabled={busy || (monthly ? !preview : series && !weekdays.length)}>Save {series ? "series" : "reminder"}</button>
    </div>
  </form>;
}

export function ReminderSchedule({ timezone, owner }: { timezone: string; owner: string }) {
  const [items, setItems] = useState<Reminder[]>();
  const { rows, controls } = useReminderPages(items);
  const [edit, setEdit] = useState<Edit>();
  const [notice, setNotice] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(false);
  const generation = useRef(0);
  const retry = useRef<{ key: string; request_id: string } | undefined>(undefined);
  const refresh = useCallback(async () => {
    const ticket = ++generation.current;
    try {
      const result = await readOpenReminders<Reminder>(daemonRequest);
      if (ticket !== generation.current) return;
      setItems(result.reminders);
      setError(false);
    } catch { if (ticket === generation.current) setError(true); }
  }, []);
  useEffect(() => {
    void refresh();
    const interval = window.setInterval(refresh, 5000);
    const changed = () => {
      setNotice("");
      setItems(undefined);
      void refresh();
    };
    window.addEventListener("owner-reminders-changed", changed);
    return () => {
      ++generation.current;
      window.clearInterval(interval);
      window.removeEventListener("owner-reminders-changed", changed);
    };
  }, [refresh]);

  async function change(action: string, item?: Reminder, values: Record<string, unknown> = {}) {
    if (busy) return;
    const key = JSON.stringify([action, item?.id, values]);
    const request_id = retry.current?.key === key ? retry.current.request_id : crypto.randomUUID().replaceAll("-", "");
    retry.current = {key, request_id};
    setBusy(true);
    setNotice("");
    let feedback = "";
    try {
      if (action === "create") {
        const storageKey = "alphonse.desktop.ownerReminder.pending." + owner;
        const { pending, unreadable } = inspectPendingReminder(localStorage, storageKey);
        if (unreadable !== undefined || (pending && pending.request_id !== request_id)) {
          feedback = "Your new reminder hasn’t been sent. Review the earlier request above, then save again.";
          return;
        }
        await submitPendingReminder(daemonRequest, localStorage, storageKey, {
          request_id, message: String(values.message), due_at: String(values.due_at),
        });
      } else if (action === "create_series") {
        const saved = await daemonRequest<Reminder>("owner_reminder_series_create", { ...values, request_id });
        if (!saved?.series_id || !saved.due_at) throw Error();
      } else if (action === "cancel" || action === "resolve") {
        const result = await daemonRequest<{ status: string }>("owner_reminder_" + action, { id: item!.id });
        if (result?.status !== (action === "cancel" ? "cancelled" : "owner_resolved")) throw Error();
      } else {
        const result = await daemonRequest<{ status: string }>("owner_reminder_control", { id: item!.id, action, request_id, values });
        if (result?.status !== "updated") throw Error();
      }
      retry.current = undefined;
      setEdit(undefined);
      feedback = action.startsWith("cancel") ? "Cancelled." : "Desktop reminders updated.";
    } catch {
      if (action === "create") {
        try {
          const pending = readPendingReminder(localStorage, "alphonse.desktop.ownerReminder.pending." + owner);
          if (pending?.request_id === request_id) {
            setEdit(undefined);
            retry.current = undefined;
          } else {
            feedback = "Save unconfirmed. Check your reminder before trying again.";
          }
        } catch { feedback = "Reminder storage unavailable. Check your reminders before trying again."; }
        return;
      }
      feedback = values.month_day ? "Save unconfirmed. Check the reminder list before trying again. Recheck the date if the time or zone changed." :
        "Change unconfirmed. Check the refreshed list before retrying. Changes to one alert must stay before the next one.";
    } finally {
      window.dispatchEvent(new Event("owner-reminders-changed"));
      setNotice(feedback);
      setBusy(false);
    }
  }

  return <>
    <OwnerReminderGrants key={owner} />
    <p>Private alerts on this Desktop while it’s open. Times below use {timezone}.</p>
    {notice && <p role="status">{notice}</p>}
    {error && <p role="alert">Reminder status unavailable. <button onClick={refresh}>Retry</button></p>}
    {edit ? <ReminderForm edit={edit} timezone={timezone} busy={busy || error} cancel={() => setEdit(undefined)}
      save={(series, fields) => void change((edit.item ? "edit" : "create") + (series ? "_series" : ""), edit.item, fields)} /> :
    !error && <>
      <button type="button" disabled={busy} onClick={() => setEdit({series:false})}><Plus /> New reminder</button>
      {items?.length === 0 && <p>No upcoming Desktop reminders.</p>}
      {controls}
      {rows.map(item => <article key={item.id} aria-label={item.message} className="time-card">
        <strong>{item.message}</strong>
        <p>{item.paused ? "Paused" : (item.state === "offered" ? "Review unconfirmed · " : "Next · ") +
          displayDate(item.due_at, timezone)}</p>
        {!item.paused && <div className="time-actions">
          <button disabled={busy} onClick={() => void change("snooze", item, {minutes:10})}>Snooze 10 min</button>
          {item.state === "offered" ? <button disabled={busy} onClick={() => void change("resolve", item)}>Mark reviewed</button> : <>
            <button disabled={busy} onClick={() => setEdit({item, series:false})}>Edit this alert</button>
            {item.series_id ? <button disabled={busy} onClick={() => void change("skip",item)}>Skip next</button> :
              <button className="time-stop" disabled={busy} onClick={() => void change("cancel",item)}>Cancel alert</button>}
          </>}
        </div>}
        {item.series_id && <><small>Series · {item.month_day ? monthlyLabel(item.month_day) : item.weekdays?.map(day => days[day]).join(", ")} · {item.local_time} {item.timezone}</small>
          {item.state === "pending" && <div className="time-actions">
            <button disabled={busy} onClick={() => void change(item.paused ? "resume" : "pause",item)}>{item.paused ? "Resume series" : "Pause series"}</button>
            <button disabled={busy} onClick={() => setEdit({item, series:true})}>Edit series</button>
            <button className="time-stop" disabled={busy} onClick={() => {
              if (window.confirm("Cancel all future alerts in this series?")) void change("cancel_series",item);
            }}>Cancel series</button>
          </div>}</>}
      </article>)}
    </>}
  </>;
}
