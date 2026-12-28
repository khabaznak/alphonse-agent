import { useEffect, useState } from "react";
import { ArrowUpRight, Bell, Send, Timer } from "lucide-react";
import { daemonRequest } from "./api";
import { useReminders } from "./reminderWatch";
import { duration } from "./ownerReminderTime";
import type { TimerSession } from "./OwnerTimers";
import "./reminderWidget.css";

function clock(at: number, timezone: string, now: number) {
  const date = new Date(at);
  const day = new Intl.DateTimeFormat(undefined, { timeZone: timezone });
  return date.toLocaleString(undefined, { timeZone: timezone, hour: "numeric", minute: "2-digit", second: "2-digit",
    timeZoneName: "short", ...(day.format(date) !== day.format(now) ? { month: "short", day: "numeric" } : {}) });
}

function countdown(remaining: number) {
  if (remaining <= 0) return "Due";
  if (remaining >= 86400000) return Math.floor(remaining / 86400000) + "d " + Math.floor(remaining / 3600000) % 24 + "h";
  return duration(remaining);
}

function TimerRow({ timer, now, timezone }: { timer: TimerSession; now: number; timezone: string }) {
  const paused = timer.status === "paused";
  return <li>
    <div className="reminder-widget-top"><span><Timer aria-hidden="true" /> Desktop timer</span>
      <b role="timer">{paused ? "Paused" : duration(timer.phase_remaining_ms)}</b>
    </div>
    <strong dir="auto">{timer.title}</strong>
    <small>{timer.phase_label !== timer.title && timer.phase_label + " · "}
      {paused ? duration(timer.remaining_ms) + " left" : "Ends " + clock(now + timer.remaining_ms, timezone, now)}
    </small>
    {timer.next_label && <small>Next · {timer.next_label}</small>}
  </li>;
}

type Props = {
  owner: string; timezone: string; sessions?: TimerSession[];
  manage?: (tab: "timers" | "reminders") => void; onConversation?: (originAt: string) => void;
};

/** Bind confirmations and late receipts to the original owner and session.
 * A restored database can reuse the same reminder ID for another plan. */
export function ReminderWidget(props: Props) {
  const view = useReminders(props.owner);
  return <ReminderView key={JSON.stringify([props.owner, view.generation])} {...props} view={view} />;
}

/** The Reminders tab already has editable Desktop rows. Show just the
 * private Telegram checks there, and all sources together in At hand. */
function ReminderView({ timezone, sessions, manage, onConversation, view }: Props & {
  view: ReturnType<typeof useReminders>;
}) {
  const { items, failed, retry, refreshing } = view;
  const [now, setNow] = useState(Date.now);
  const [confirming, setConfirming] = useState("");
  const [busy, setBusy] = useState(false);
  // A verified cancellation can precede its notice. Keep that action
  // unavailable through delayed reads, until reconciliation or disconnect.
  const [cancelled, setCancelled] = useState<string[]>([]);
  useEffect(() => {
    if (cancelled.some(id => !items?.some(item => item.id === id))) {
      setCancelled(ids => ids.filter(id => items?.some(item => item.id === id)));
    }
  }, [items, cancelled]);
  const [notice, setNotice] = useState("");
  const inDrawer = !!manage;
  const upcoming = items?.filter(item => !cancelled.includes(item.id) && (inDrawer || item.channel === "telegram"));
  const counting = upcoming?.some(item => item.state === "pending");
  useEffect(() => {
    if (!counting) return;
    const tick = () => setNow(Date.now());
    tick();
    const id = window.setInterval(tick, 1000);
    return () => window.clearInterval(id);
  }, [counting]);
  useEffect(() => {
    if (confirming && !items?.some(item => item.id === confirming && item.state === "pending")) setConfirming("");
  }, [items, confirming]);
  async function cancel(id: string) {
    if (busy || refreshing || confirming !== id) return;
    setBusy(true);
    try {
      const result = await daemonRequest<{scheduled_task_id: string; status: string; execution_may_have_started: boolean}>(
        "experimental_owner_cancel_schedule", { scheduled_task_id: id });
      if (result?.scheduled_task_id !== id || result.status !== "cancelled") throw new Error();
      setCancelled(ids => [...ids, id]);
      setNotice(result.execution_may_have_started ? "Cancelled. A send already in progress may still arrive." : "Telegram reminder cancelled.");
    } catch {
      setNotice("Cancellation unconfirmed. Check the chat and current reminders before trying again.");
    } finally {
      setConfirming("");
      setBusy(false);
      window.dispatchEvent(new Event("owner-reminders-changed"));
    }
  }
  if (!inDrawer && !failed && !notice && !upcoming?.length) return null;
  return <section className="reminder-widget" aria-label={inDrawer ? "Active reminders and timers" : "Telegram reminders"}>
    {!inDrawer && <h3>Telegram reminders</h3>}
    {failed ? <p role="alert">Couldn’t check reminders. <button onClick={retry}>Retry</button></p>
      : !upcoming ? <p>Checking reminders…</p>
      : !upcoming.length && !sessions?.length && !notice && <p>No active reminders or timers.</p>}
    {notice && <p role="status">{notice}</p>}
    <ul>
      {sessions?.map(timer => <TimerRow key={timer.id} timer={timer} now={Date.now()} timezone={timezone} />)}
      {upcoming?.map(item => {
        const telegram = item.channel === "telegram";
        const due = Date.parse(item.due_at);
        const status = { pending: countdown(due - now), paused: "Paused", unconfirmed: "Unconfirmed",
          accepted: "Accepted", offered: "Review" }[item.state];
        return <li key={item.id} className={"reminder-state-" + item.state}>
          <div className="reminder-widget-top">
            <span>{telegram ? <><Send aria-hidden="true" /> Telegram</> : <><Bell aria-hidden="true" /> Desktop</>}</span>
            <b role={item.state === "pending" ? "timer" : undefined}>{status}</b>
          </div>
          <strong dir="auto">{item.message}</strong>
          <small>Due <time dateTime={item.due_at}>{clock(due, timezone, now)}</time></small>
          {telegram && <small>Same private chat · {item.delegated ? "Delegated · " + (item.activity || "All activities") : "One-time request"}</small>}
          {item.state === "unconfirmed" && <p>Check Telegram before acting. Use a backup alarm if needed. No automatic retry.</p>}
          {item.state === "accepted" && <p>Telegram accepted the alert. Phone receipt is unknown.</p>}
          {item.state === "offered" && <p>Check Desktop reminders for this alert.</p>}
          {item.id === confirming ? <div className="reminder-widget-actions">
            <span>Cancel this Telegram alert?</span>
            <button disabled={busy} onClick={() => setConfirming("")}>Keep</button>
            <button disabled={busy} aria-disabled={refreshing || busy} onClick={() => void cancel(item.id)}>Yes, cancel</button>
          </div> : <div className="reminder-widget-actions">
            {item.origin_at && onConversation && <button type="button" aria-disabled={refreshing} onClick={() => { if (!refreshing) onConversation(item.origin_at!); }}>
              Conversation <ArrowUpRight aria-hidden="true" /></button>}
            {telegram && item.state === "pending" && <button type="button" disabled={busy} aria-disabled={refreshing || busy}
              onClick={() => { if (!refreshing) { setNotice(""); setConfirming(item.id); } }}>Cancel alert</button>}
          </div>}
        </li>;
      })}
    </ul>
    {manage && <div className="reminder-widget-actions">
      <button onClick={() => manage("reminders")}>Manage reminders</button>
      <button onClick={() => manage("timers")}>Timers</button>
    </div>}
  </section>;
}
