import { useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import type { OwnerRequest } from "./ownerConversation";
import { readPendingReminder, reconcilePendingReminder, submitPendingReminder, type PendingReminder, type ReminderState } from "./ownerReminderSubmission";

type Offered = { id: string; message: string; due_at: string; acknowledgement_token: string };
type OpenReminder = { id: string; message: string; due_at: string; state: "pending" | "offered"; paused?: boolean; series_id?: string };

export function reminderStateMessage(state: ReminderState): string {
  if (state === "cancelled") return "This reminder was already cancelled; it will not appear.";
  if (state === "acknowledged") return "This reminder was already reviewed; it will not repeat.";
  if (state === "offered") return "This reminder was already offered; check unconfirmed reminders below.";
  return "Reminder saved for this Desktop. It appears while Desktop is open.";
}

export async function takeVisibleReminder(request: OwnerRequest, active: boolean): Promise<Offered | null> {
  if (!active) return null;
  return (await request<{ reminder: Offered | null }>("owner_reminder_take", {})).reminder;
}

export async function dismissOfferedReminder(request: OwnerRequest, offered: Offered): Promise<void> {
  await request("owner_reminder_ack", { id: offered.id, token: offered.acknowledgement_token });
}

export function OwnerReminderOffer({ message, onDismiss }: { message: string; onDismiss: () => void }) {
  return <div role="alert"><strong>Reminder:</strong> {message}
    <button type="button" onClick={onDismiss}>Dismiss</button></div>;
}

export function OwnerReminderRecovery({ reminders, onResolve, onCancel }: {
  reminders: OpenReminder[]; onResolve: (id: string) => void; onCancel: (id: string) => void;
}) {
  if (!reminders.length) return null;
  return <details><summary>Upcoming and unconfirmed Desktop reminders</summary>
    {reminders.map(item => <p key={item.id}>{item.message} — {item.paused ? "Paused" : new Date(item.due_at).toLocaleString()}
      {item.state === "offered" ? <> · Pickup unconfirmed; it will not be automatically repeated.
        <button type="button" onClick={() => onResolve(item.id)}>Mark reviewed</button></> :
        item.series_id ? " · Manage in Reminders & timers" : <button type="button" onClick={() => onCancel(item.id)}>Cancel</button>}
    </p>)}
  </details>;
}

/** Explicit local-owner reminders. Due reminders are offered only once. */
export function OwnerReminders({ request, active, ownerId, pendingTarget, managementTarget, onAttentionCountChange }: {
  request: OwnerRequest; active: boolean; ownerId: string; pendingTarget?: HTMLElement | null; managementTarget?: HTMLElement | null; onAttentionCountChange?: (count: number) => void;
}) {
  const [notice, setNotice] = useState("");
  const [offered, setOffered] = useState<Offered | null>(null);
  const [reminders, setReminders] = useState<OpenReminder[]>([]);
  const [remindersChecked, setRemindersChecked] = useState(false);
  const [correlation, setCorrelation] = useState<{ key: string; reminderId: string | null }>();
  const [busy, setBusy] = useState(false);
  const [pending, setPending] = useState<PendingReminder | null>(null);
  const pendingKey = `alphonse.desktop.ownerReminder.pending.${ownerId}`;
  const shownRef = useRef<Offered | null>(null);

  useEffect(() => {
    if (!active || !ownerId) return;
    const check = () => {
      try {
        const item = readPendingReminder(window.localStorage, pendingKey);
        setPending(item);
        setNotice("");
      }
      catch { setNotice("A pending reminder request cannot be checked. It may already be saved."); }
    };
    check();
    window.addEventListener("owner-reminders-changed", check);
    return () => window.removeEventListener("owner-reminders-changed", check);
  }, [active, ownerId, pendingKey]);

  useEffect(() => {
    if (!active) {
      setReminders([]);
      setRemindersChecked(false);
      return;
    }
    let mounted = true;
    let polling = false;
    const check = async () => {
      if (polling) return;
      polling = true;
      try {
        const result = shownRef.current ?? await takeVisibleReminder(request, active);
        if (!mounted) return;
        if (result && !shownRef.current) {
          shownRef.current = result;
          setOffered(result);
        }
        const open = await request<{ reminders: OpenReminder[] }>("owner_reminder_list", {});
        if (!mounted) return;
        if (result && shownRef.current?.id === result.id && !open.reminders.some(item => item.id === result.id && item.state === "offered")) {
          shownRef.current = null;
          setOffered(null);
        }
        setReminders(open.reminders.filter(item => item.id !== result?.id));
        setRemindersChecked(true);
        setNotice(current => current === "Reminders are unavailable. Try again when Desktop is connected." ? "" : current);
      } catch {
        if (mounted) {
          setReminders([]);
          setRemindersChecked(false);
          setNotice("Reminders are unavailable. Try again when Desktop is connected.");
        }
      } finally { polling = false; }
    };
    void check();
    const timer = window.setInterval(() => void check(), 5000);
    window.addEventListener("owner-reminders-changed", check);
    return () => { mounted = false; window.clearInterval(timer); window.removeEventListener("owner-reminders-changed", check); };
  }, [active, request]);

  const unconfirmed = new Map(reminders.filter(item => item.state === "offered").map(item => [item.id, item]));
  if (offered) unconfirmed.set(offered.id, { ...offered, state: "offered" });
  // Equal content and timing signal a possible overlap, but they never
  // establish identity between an offered reminder and a saved request.
  const possibleMatches = pending ? [...unconfirmed.values()].filter(item =>
    item.message === pending.message.trim() && Date.parse(item.due_at) === Date.parse(pending.due_at)) : [];
  const correlationKey = pending && possibleMatches.length ? `${pending.request_id}:${possibleMatches.map(item => item.id).sort().join(",")}` : "";
  useEffect(() => {
    if (!active || !remindersChecked || !pending || !correlationKey) {
      setCorrelation(undefined);
      return;
    }
    let live = true;
    void request<{ reminder: { id: string; message: string; due_at: string } | null }>("owner_reminder_lookup", { request_id: pending.request_id })
      .then(result => {
        const found = result?.reminder;
        if (!live || (found !== null && (!found || typeof found.id !== "string" || !found.id
          || found.message !== pending.message.trim() || Date.parse(found.due_at) !== Date.parse(pending.due_at)))) return;
        setCorrelation({ key: correlationKey, reminderId: found?.id ?? null });
      }).catch(() => {});
    return () => { live = false; };
  }, [active, remindersChecked, pending, correlationKey, request]);
  const pendingIsDistinct = pending && (!correlationKey || (correlation?.key === correlationKey
    && !possibleMatches.some(item => item.id === correlation.reminderId)));
  const attentionCount = active && remindersChecked ? unconfirmed.size + Number(Boolean(pendingIsDistinct)) : 0;
  useEffect(() => { onAttentionCountChange?.(attentionCount); }, [attentionCount, onAttentionCountChange]);

  const submit = async (item: PendingReminder) => {
    setBusy(true);
    try {
      const state = await submitPendingReminder(request, window.localStorage, pendingKey, item);
      window.dispatchEvent(new Event("owner-reminders-changed"));
      setNotice(reminderStateMessage(state));
    } catch {
      setNotice("Reminder could not be confirmed. Check it or retry the exact saved request.");
    } finally { setBusy(false); }
  };

  const checkPending = async () => {
    if (!pending || busy) return;
    setBusy(true);
    try {
      const found = await reconcilePendingReminder(request, window.localStorage, pendingKey, pending);
      if (found) {
        window.dispatchEvent(new Event("owner-reminders-changed"));
        setNotice(reminderStateMessage(found));
      }
      else setNotice("The request was not found yet. You can safely retry the exact saved request.");
    } catch { setNotice("The pending reminder could not be checked; it has not been repeated."); }
    finally { setBusy(false); }
  };

  if (!active) return null;
  const recovery = <>
    {pending && <div role="status"><p>A reminder request may already be saved: {pending.message} — {new Date(pending.due_at).toLocaleString()}.</p>
      <button type="button" disabled={busy} onClick={() => void checkPending()}>Check saved reminder</button>
      <button type="button" disabled={busy} onClick={() => void submit(pending)}>Retry same request</button>
      <button type="button" disabled={busy} onClick={() => {
        try {
          window.localStorage.removeItem(pendingKey);
          window.dispatchEvent(new Event("owner-reminders-changed"));
          setNotice("Tracking stopped. If it was saved, the reminder may still appear later.");
        }
        catch { setNotice("The pending request could not be cleared."); }
      }}>Stop tracking (a saved reminder may still appear)</button>
    </div>}
    {notice && <p role="status">{notice}</p>}
  </>;
  const management = <section aria-label="Desktop reminder recovery">
    {!pendingTarget && recovery}
    <OwnerReminderRecovery reminders={reminders}
      onResolve={id => void request("owner_reminder_resolve", { id })
        .then(() => setReminders(current => current.filter(row => row.id !== id)))
        .catch(() => setNotice("That reminder could not be cleared."))}
      onCancel={id => void request("owner_reminder_cancel", { id })
        .then(() => setReminders(current => current.filter(row => row.id !== id)))
        .catch(() => setNotice("That reminder could not be cancelled; it may already be due."))} />
  </section>;
  return <>
    {pendingTarget && createPortal(recovery, pendingTarget)}
    {managementTarget && createPortal(management, managementTarget)}
    {offered && typeof document !== "undefined" && createPortal(<div className="owner-reminder-alert">
      <OwnerReminderOffer message={offered.message} onDismiss={() => void dismissOfferedReminder(request, offered)
        .then(() => { setOffered(null); shownRef.current = null; })
        .catch(() => setNotice("Reminder acknowledgement could not be confirmed; the reminder remains visible."))} />
      {notice && <p role="status">{notice}</p>}
    </div>, document.body)}
  </>;
}
