import { useCallback, useLayoutEffect, useRef, useState } from "react";
import { daemonRequest } from "./api";
import { WorkDashboardIcon } from "./WorkDashboardIcon";
import "./commitment-review.css";

type Action = "archive" | "cancel" | "replace";
type Replacement = { message: string; day: number; local_time: string; timezone: string; next_run_at: string };
export type Commitment = {
  id: string; version: string; kind: "notice" | "schedule"; title: string; schedule_id: string | null;
  state: "legacy" | "uncertain"; reason: string; impact: "history" | "at_risk" | "missed" | "paused";
  channel: string; last_event_at: string; last_event: string; due_at: string | null; timezone: string | null;
  private_review_eligible: boolean; attempts: number; actions: Action[]; replacement: Replacement | null;
};
export type Inventory = {
  items: Commitment[];
  history: (Resolution & { title: string; resolved_at: string })[];
  counts: { legacy: number; uncertain: number; pending: number; due: number; resolved: number };
};
type Resolution = { id: string; action: Action; status: string; successor_id: string | null; next_run_at: string | null };

// Use the existing owner recovery heartbeat. A late response must not cross
// accounts, daemon restarts, or the readback following a change.
export function useCommitments(scope: string) {
  const generation = useRef(0);
  const currentScope = useRef("");
  const [snapshot, setSnapshot] = useState<{ scope: string; data: Inventory | null }>();
  const refresh = useCallback(async () => {
    const scope = currentScope.current;
    if (!scope) return;
    const request = ++generation.current;
    try {
      const data = await daemonRequest<Inventory>("owner_commitment_review");
      if (!Array.isArray(data?.items) || !data.counts || !Array.isArray(data.history)) throw new Error();
      if (request === generation.current) {
        setSnapshot({ scope, data });
        return data;
      }
    } catch {
      if (request === generation.current) setSnapshot({ scope, data: null });
    }
  }, []);
  useLayoutEffect(() => {
    currentScope.current = scope;
    const check = () => void refresh();
    setSnapshot(undefined);
    check();
    window.addEventListener("focus", check);
    return () => { currentScope.current = ""; ++generation.current; window.removeEventListener("focus", check); };
  }, [scope, refresh]);
  const data = scope && snapshot?.scope === scope ? snapshot.data : undefined;
  return { scope, data, refresh, risks: data?.items.filter(isRisk).length || 0 };
}
export type CommitmentReview = ReturnType<typeof useCommitments>;
const isRisk = (item: Commitment) => item.private_review_eligible
  || ((item.reason === "delivery_unknown" || item.reason === "route_unavailable") && item.impact === "at_risk");
const labelFor = (item: Commitment) => item.reason === "provider_accepted" ? "Accepted by Telegram" : impact[item.impact];
const impact = { history: "History", paused: "Paused", missed: "Missed", at_risk: "At risk" };
const reasons: Record<string, string> = {
  route_unavailable: "The connection is missing or disabled. Check Integrations before trying again.",
  retired_route: "The earlier delivery route is retired. This notice won’t be sent.",
  linked_record: "A linked or protected record needs separate review. Changes are unavailable here.",
  unverified_recipient: "The original recipient can’t be verified. Contents and controls are withheld.",
  delivery_unknown: "Delivery is unconfirmed. Check the destination before arranging another alert.",
  legacy_worker: "The earlier scheduler no longer runs. This schedule can’t resume.",
  unsupported_recurrence: "The earlier scheduler no longer runs. Its recurrence can’t be converted or resumed.",
  execution_unknown: "The run may have started. Check what happened before arranging a replacement.",
  unverified_origin: "The original schedule’s ownership or source can’t be verified. Changes are restricted.",
  provider_accepted: "Telegram accepted the message. That doesn’t confirm anyone saw it. Alphonse can finish recording the receipt without sending again.",
  failed_execution: "The last run failed. Check the result before arranging a replacement.",
};
const events: Record<string, string> = {
  worker_claimed: "Worker claimed the run", created: "Recorded", updated: "Updated", attempted: "Attempt recorded", executed: "Run recorded", attention: "Flagged",
};
const status = { cancel: "cancelled", archive: "archived", replace: "replaced" };
const actionLabels = { cancel: "Cancel schedule", archive: "Archive without sending", replace: "Replace schedule" };

function when(value: string, zone: string | null) {
  try {
    return new Intl.DateTimeFormat(undefined, {
      dateStyle: "medium", timeStyle: "short", timeZone: zone || "UTC",
    }).format(new Date(value)) + " · " + (zone || "UTC");
  } catch { return "Time unavailable"; }
}

export function CommitmentBanner({ review, open }: { review: CommitmentReview; open: () => void }) {
  const { data, risks } = review;
  if (risks) return <section className="wd-attention cr-warning" aria-label="Private commitment warning">
    <span className="wd-prompt-mark"><WorkDashboardIcon name="flag" /></span>
    <div className="wd-focus-content"><strong>{risks} {risks === 1 ? "commitment" : "commitments"} at risk or missed</strong>
      <span>Check your schedules and delivery history.</span></div>
    <button type="button" className="wd-button" onClick={open}>Review commitments</button>
  </section>;
  return <p className="wd-source-note cr-link">
    <button type="button" className="wd-text-button" onClick={open}>Review commitments</button>
    {data === null ? "Couldn’t check your schedules and notices." : data && !!data.items.length && "Schedules and notices · " + data.items.length}
  </p>;
}

function MonthlyPreview({ replacement }: { replacement: Replacement }) {
  const { message, day, local_time, next_run_at, timezone } = replacement;
  return <div className="cr-plan">
    <strong>Monthly Desktop reminder</strong>
    <p>{message}</p>
    <p>Private alerts appear only while Desktop is open.</p>
    <p>{day === -1 ? "Last day" : "Day " + day} of each month at {local_time} · {timezone}</p>
    <p>First reminder · {when(next_run_at, timezone)}</p>
    <p>{day > 28 && "Shorter months without this day are skipped. "}If clocks change, missing times are skipped and repeated times run once at the first occurrence.</p>
  </div>;
}

function Evidence({ item }: { item: Commitment }) {
  return <>
    <p>{reasons[item.reason] || "This item needs separate review."}</p>
    <dl className="cr-facts">
      <dt>Channel</dt><dd>{item.channel}</dd>
      <dt>{events[item.last_event] || "Last update"}</dt><dd>{when(item.last_event_at, item.timezone)}</dd>
      {item.due_at && <><dt>Original due time</dt><dd>{when(item.due_at, item.timezone)}</dd></>}
      {item.kind === "schedule" && <><dt>Next run</dt><dd>{item.state === "legacy" || item.impact === "paused" ? "None" : "Unconfirmed"}</dd></>}
    </dl>
    {item.last_event === "worker_claimed"
      ? <p>The worker picked up the run. It’s unclear whether delivery started.</p>
      : item.reason !== "provider_accepted" && <p>{item.attempts ? "Recorded attempts · " + item.attempts + ". " : "No attempt recorded. "}Earlier delivery is unconfirmed.</p>}
    {!item.actions.length && item.reason !== "provider_accepted" && <p>Review only. Alphonse can’t safely change this record.</p>}
    {item.kind === "schedule" && item.state === "legacy" && !item.replacement && item.actions.includes("cancel") &&
      <p>Automatic replacement is unavailable. Ask Alphonse to check the timing and delivery before creating a new schedule.</p>}
  </>;
}

type Selection = { item: Commitment; action?: Action };
export function CommitmentPanel({ review, initial, onChanged }: { review: CommitmentReview; initial?: Commitment; onChanged: () => void }) {
  const { data, refresh } = review;
  const [selection, setSelection] = useState<Selection | undefined>(initial && { item: initial });
  const [notice, setNotice] = useState("");
  const [conflict, setConflict] = useState(false);
  const [busy, setBusy] = useState(false);
  const pending = useRef(false);
  const heading = useRef<HTMLHeadingElement>(null);
  const opened = useRef(initial?.id);
  const opener = useRef<HTMLButtonElement>(null);
  const selected = selection && data?.items.find(row => row.id === selection.item.id && row.version === selection.item.version);
  const action = selection?.action;
  const stale = !!selection && (!selected || (action && !selected.actions.includes(action)));
  useLayoutEffect(() => {
    if (!selection && !notice && opener.current) {
      opener.current.focus();
      return;
    }
    const target = heading.current;
    if (!target) return;
    target.focus({ preventScroll: true });
    const dialog = target.closest("dialog");
    if (dialog) dialog.scrollTop = 0;
  }, [selection, notice, stale, !!data]);
  function back() {
    setSelection(undefined);
    setNotice("");
  }
  async function resolve(item: Commitment, choice: Action) {
    if (pending.current) return;
    pending.current = true;
    setBusy(true);
    let receipt: Resolution | undefined;
    try {
      const result = await daemonRequest<Resolution>("owner_commitment_resolve", {
        id: item.id, version: item.version, action: choice, request_id: crypto.randomUUID().replaceAll("-", ""),
      });
      if (result?.id === item.id && result.action === choice && result.status === status[choice]
        && (choice !== "replace" || (result.successor_id && result.next_run_at && item.replacement
          && Date.parse(result.next_run_at) === Date.parse(item.replacement.next_run_at)))) receipt = result;
    } catch { /* A dropped reply does not prove the operation failed. */ }
    const current = await refresh();
    onChanged();
    const record = current?.history.find(row => row.id === item.id);
    const verified = receipt && record && record.action === choice && record.status === receipt.status
      && record.successor_id === receipt.successor_id && record.next_run_at === receipt.next_run_at
      && !current?.items.some(row => row.id === item.id);
    setConflict(!verified);
    if (verified) {
      const outcome = choice === "archive" ? "Archived without sending." : choice === "cancel" ? "Cancelled. History kept."
        : "Replaced. Next Desktop reminder · " + when(item.replacement!.next_run_at, item.replacement!.timezone);
      setNotice(item.title + " · " + outcome);
    } else {
      setNotice("The change couldn’t be verified. The item or your access may have changed. Check the latest records before trying again.");
    }
    setSelection(undefined);
    setBusy(false);
    pending.current = false;
  }
  if (busy) return <p role="status">Checking the result…</p>;
  if (!data || stale) return <>
    <p role="status">{!data ? data === null ? "Couldn’t check your records. Check your connection and owner access." : "Checking your records…"
      : "This item has changed or is no longer available. Review the latest records before making a change."}</p>
    {notice && <p role="status">{notice}</p>}
    {(data === null || stale) && <button className="wd-button" onClick={() => { setSelection(undefined); void refresh(); }}>Refresh review</button>}
  </>;
  if (selected) return <section className="cr-detail">
    <h3 tabIndex={-1} ref={heading}>{selected.title}</h3>
    <small title={selected.id}>{labelFor(selected)} · Reference {selected.id.slice(0, 12)}</small>
    {action ? <p>{selected.channel} · {when(selected.due_at || selected.last_event_at, selected.timezone)}<br />Earlier delivery is unconfirmed.</p>
      : <Evidence item={selected} />}
    {action ? <>
      <div className="cr-plan"><strong>Preview · {actionLabels[action]}</strong>
        <p>{action === "archive" ? "Keep this one notice in history without sending it."
          : action === "cancel" ? "Stop future runs of this schedule. Past activity stays in history. Any work already started may still finish."
          : "Create and verify this reminder before retiring the original schedule. Keep its history and skip past dates."}</p>
        {action === "replace" && selected.replacement && <MonthlyPreview replacement={selected.replacement} />}
      </div>
      <div className="cr-actions"><button type="button" className="wd-button" onClick={back}>Leave unchanged</button>
        <button type="button" className="wd-button wd-primary" onClick={() => void resolve(selected, action)}>{actionLabels[action]}</button></div>
    </> : <div className="cr-actions">
      <button type="button" className="wd-button" onClick={back}>{selected.actions.length ? "Leave unchanged" : "Back to review"}</button>
      {selected.actions.map(choice => choice === "replace" && !selected.replacement ? null :
        <button type="button" className="wd-button" key={choice} onClick={() => { setSelection({ item: selected, action: choice }); }}>
          Preview {choice === "archive" ? "archive" : choice === "cancel" ? "cancellation" : "replacement"}
        </button>)}
    </div>}
  </section>;
  const { counts, items } = data;
  return <>
    {notice && <p role="status" className={conflict ? "wd-question-confirmation" : "cr-plan"}>{notice}</p>}
    <h3 tabIndex={-1} ref={heading}>Schedules and notices</h3>
    <p>{items.length ? "These records don’t block unrelated work. Review one to see your options." : "No schedules or notices need review."}</p>
    <p>{counts.legacy} legacy · {counts.uncertain} uncertain · {counts.resolved} resolved</p>
    {[true, false].map(risk => {
      const rows = items.filter(item => isRisk(item) === risk);
      return rows.length ? <section className="cr-group" key={String(risk)}>
        <h3>{risk ? "Missed or at risk" : "Other records and history"}</h3>
        {rows.map(item => <button type="button" className="cr-row" key={item.id}
          ref={item.id === opened.current ? opener : undefined}
          onClick={() => { opened.current = item.id; setNotice(""); setSelection({ item }); }}>
          <span><strong>{item.title}</strong><small>{labelFor(item)} · {item.channel} · {when(item.due_at || item.last_event_at, item.timezone)}</small></span>
          <WorkDashboardIcon name="right" />
        </button>)}
      </section> : null;
    })}
    {!!data.history.length && <details className="cr-group"><summary>Resolution history ({data.history.length})</summary>
      {data.history.map(row => <p key={row.id}><strong>{row.title}</strong> · {row.status} · {when(row.resolved_at, "UTC")}</p>)}
    </details>}
  </>;
}
