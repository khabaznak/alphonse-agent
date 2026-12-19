import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { daemonRequest } from "./api";
import { resolveLocalReminderTime } from "./ownerReminderTime";
import type { Commitment } from "./CommitmentReview";
import "./new-reminder-from-review.css";

type Receipt = { id: string; state: string; message: string; due_at: string };
type Draft = Pick<Receipt, "message" | "due_at">;
const localZone = Intl.DateTimeFormat().resolvedOptions().timeZone;

function displayTime(instant: string) {
  return new Intl.DateTimeFormat(undefined, {
    dateStyle: "medium", timeStyle: "long", timeZone: localZone,
  }).format(new Date(instant));
}

async function lookup(request_id: string) {
  const { reminder } = await daemonRequest<{ reminder: Receipt | null }>("owner_reminder_lookup", { request_id });
  if (reminder !== null && (!reminder || !/^[a-f0-9]{32}$/.test(reminder.id)
    || !Number.isFinite(Date.parse(reminder.due_at)) || !reminder.message?.trim()
    || !["pending", "offered", "acknowledged", "cancelled"].includes(reminder.state))) throw new Error();
  return reminder;
}

export function NewReminderFromReview({ item, onBack, onChanged }: {
  item: Commitment; onBack: () => void; onChanged: () => void;
}) {
  const [message, setMessage] = useState(item.title);
  const [when, setWhen] = useState("");
  const [draft, setDraft] = useState<Draft>();
  const [saved, setSaved] = useState<Receipt>();
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(!item.can_create_reminder);
  const inFlight = useRef(false);
  const heading = useRef<HTMLHeadingElement>(null);
  const requestId = item.reminder_request_id;
  useLayoutEffect(() => {
    heading.current?.focus({ preventScroll: true });
    const dialog = heading.current?.closest("dialog");
    if (dialog) dialog.scrollTop = 0;
  }, [draft, saved]);
  useEffect(() => {
    if (item.can_create_reminder || !requestId || saved || inFlight.current) return;
    let current = true;
    setBusy(true);
    void lookup(requestId).catch(() => null).then(receipt => {
      if (!current) return;
      setBusy(false);
      if (receipt) setSaved(receipt);
      else setError("I couldn’t verify the saved reminder. Check your reminders before creating another.");
    });
    return () => { current = false; };
  }, [item.can_create_reminder, requestId, saved]);

  function preview() {
    if (!message.trim()) return setError("Enter a message.");
    let due_at: string;
    try {
      due_at = resolveLocalReminderTime(when);
    } catch {
      return setError("Choose a valid local time that occurs exactly once.");
    }
    const delay = Date.parse(due_at) - Date.now();
    if (delay <= 0 || delay > 366 * 86400000) {
      return setError("Choose a valid future time within the next 366 days.");
    }
    setError("");
    setDraft({ message: message.trim(), due_at });
  }

  async function confirm() {
    if (inFlight.current || !draft || !requestId || !item.can_create_reminder) return;
    if (Date.parse(draft.due_at) <= Date.now()) {
      setDraft(undefined);
      setError("That time has passed. Choose a future time.");
      return;
    }
    inFlight.current = true;
    setBusy(true);
    setError("");
    try {
      try {
        await daemonRequest("owner_commitment_reminder", {
          id: item.id, version: item.version, request_id: requestId, ...draft,
        });
      } catch { /* A dropped reply does not establish whether the save committed. */ }
      const receipt = await lookup(requestId);
      if (!receipt || receipt.message !== draft.message || Date.parse(receipt.due_at) !== Date.parse(draft.due_at)) {
        throw new Error();
      }
      setSaved(receipt);
    } catch {
      setError("I couldn’t verify this reminder. Check the latest record before trying again.");
    } finally {
      setBusy(false);
      inFlight.current = false;
      onChanged();
    }
  }

  const showDraft = requestId && item.can_create_reminder && !saved;
  return <section className="cr-detail cr-new-reminder">
    <h3 tabIndex={-1} ref={heading}>{saved ? "Desktop reminder" : draft ? "Review new reminder" : "New Desktop reminder"}</h3>
    {saved ? <div className="cr-plan" role="status">
      <strong>{saved.state === "pending" ? "Saved for you" : "Recorded status · " + saved.state}</strong>
      <p>{saved.message}</p><p>{displayTime(saved.due_at)} · {localZone}</p>
    </div> : showDraft ? <>
      <p>Only you will see this alert, while Desktop is open. The original record stays unchanged. Earlier delivery is unconfirmed.</p>
      {draft ? <div className="cr-plan">
        <strong>One reminder for you on Desktop</strong>
        <p>{draft.message}</p><p>{displayTime(draft.due_at)} · {localZone}</p>
      </div> : <>
        <label>Message<textarea value={message} maxLength={500} rows={3} onChange={e => setMessage(e.target.value)} /></label>
        <label>Date and time · {localZone}<input type="datetime-local" value={when} onChange={e => setWhen(e.target.value)} /></label>
      </>}
    </> : null}
    {busy && <p role="status">Checking the saved reminder…</p>}
    {error && <p role="alert">{error}</p>}
    <div className="cr-actions">
      <button type="button" className="wd-button" disabled={busy} onClick={onBack}>{showDraft ? "Cancel" : "Back to review"}</button>
      {showDraft && draft && <button type="button" className="wd-button" disabled={busy} onClick={() => { setDraft(undefined); setError(""); }}>Edit</button>}
      {showDraft && <button type="button" className="wd-button wd-primary" disabled={busy}
        onClick={draft ? confirm : preview}>{draft ? "Create reminder" : "Review reminder"}</button>}
    </div>
  </section>;
}
