import { useCallback, useLayoutEffect, useRef, useState } from "react";
import { daemonRequest } from "./api";
import { WorkDashboardIcon } from "./WorkDashboardIcon";
import { NewReminderFromReview } from "./NewReminderFromReview";
import "./commitment-review.css";

type Action = "archive" | "cancel" | "replace";
type Replacement = { message: string; day: number; local_time: string; timezone: string; next_run_at: string };
export type Commitment = {
  id: string; version: string; kind: "notice" | "schedule"; title: string; schedule_id: string | null;
  state: "legacy" | "uncertain"; reason: string; impact: "history" | "at_risk" | "missed" | "paused";
  channel: string; last_event_at: string; last_event: string; due_at: string | null; timezone: string | null;
  private_review_eligible: boolean; attempts: number; actions: Action[]; replacement: Replacement | null;
  attention: "active" | "dismissed" | "history"; dismissible: boolean; can_create_reminder: boolean;
  cleared?: boolean; visibility_version?: string;
  reminder_request_id?: string;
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
const isRisk = (item: Commitment) => item.attention === "active";
export function scheduleReviewStatus(item: Commitment) {
  if (isRisk(item)) return "Review required";
  if (item.attention === "dismissed") return "Warning dismissed";
  return labelFor(item);
}
function labelFor(item: Commitment) {
  if (item.reason === "provider_accepted") return "Accepted by Telegram";
  if (item.reason === "execution_unknown" || item.reason === "delivery_unknown") return "Delivery unconfirmed";
  if (item.reason === "route_unavailable") return "Connection unavailable";
  if (item.reason === "failed_execution") return "Run failed";
  return !isRisk(item) && item.impact === "at_risk" ? "History" : impact[item.impact];
}
const impact = { history: "History", paused: "Paused", missed: "Missed", at_risk: "At risk" };
const reasons: Record<string, string> = {
  route_unavailable: "The connection is missing or disabled. Check Integrations before trying again.",
  retired_route: "The earlier delivery route is retired. This notice won’t be sent.",
  linked_record: "This record is protected or linked to other work. The original stays unchanged.",
  unverified_recipient: "I can’t verify the original recipient. The contents are withheld.",
  legacy_worker: "The earlier scheduler no longer runs. This schedule can’t resume.",
  unsupported_recurrence: "The earlier scheduler no longer runs. Its recurrence can’t be converted or resumed.",
  unverified_origin: "I can’t verify who created this schedule, so I can’t change it.",
  provider_accepted: "Telegram accepted the message. That doesn’t confirm anyone saw it. Alphonse can finish recording the receipt without sending again.",
  failed_execution: "The last run failed. Check the result before arranging a replacement.",
};
const events: Record<string, string> = {
  worker_claimed: "Worker claimed the run", created: "Recorded", updated: "Updated", attempted: "Attempt recorded", executed: "Run recorded", attention: "Flagged",
};
const status = { cancel: "cancelled", archive: "archived", replace: "replaced" };
const actionLabels = { cancel: "Cancel schedule", archive: "Archive without sending", replace: "Replace schedule" };

function when(value: string, zone: string | null, brief = false) {
  try {
    return new Intl.DateTimeFormat(undefined, {
      year: "numeric", month: "short", day: "numeric", hour: "numeric", minute: "2-digit", timeZone: zone || "UTC",
      timeZoneName: brief ? "short" : undefined,
    }).format(new Date(value)) + (brief ? "" : " · " + (zone || "UTC"));
  } catch { return "Time unavailable"; }
}

export function CommitmentBanner({ review, open }: { review: CommitmentReview; open: () => void }) {
  const { data, risks } = review;
  if (risks) return <section className="wd-attention cr-warning" aria-label="Private commitment warning">
    <span className="wd-prompt-mark"><WorkDashboardIcon name="flag" /></span>
    <div className="wd-focus-content"><strong>{risks} {risks === 1 ? "commitment" : "commitments"} at risk or missed</strong>
      <span>See your options or dismiss a warning.</span></div>
    <button type="button" className="wd-button" onClick={open}>Review commitments</button>
  </section>;
  return <p className="wd-source-note cr-link">
    <button type="button" className="wd-text-button" onClick={open}>Review commitments</button>
    {data === null ? "Couldn’t check your schedules and notices." : data && !!data.items.length && "Schedules and notice history"}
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
  const unconfirmed = item.reason === "execution_unknown" || item.reason === "delivery_unknown";
  return <>
    <p className="cr-outcome">{unconfirmed
      ? item.channel === "Telegram" ? "I can’t confirm whether this reached Telegram." : "I can’t confirm whether this was delivered."
      : reasons[item.reason] || "The original outcome is unknown."}</p>
    {item.attention === "history" && item.visibility_version && <p>{item.cleared
      ? "Cleared from review. Restoring puts this back in Other records without creating a warning."
      : "Clear this from review to keep it in History. Nothing will be sent, cancelled or rescheduled."}</p>}
    {item.dismissible && <p>Dismissing this warning keeps the record in history. It won’t send, cancel or reschedule anything.</p>}
    {item.attention === "dismissed" && <p>Warning dismissed. Restoring it brings it back to your attention without changing the original record.</p>}
    {item.kind === "schedule" && item.state === "legacy" && !item.replacement && !item.reminder_request_id && item.actions.includes("cancel") &&
      <p>Automatic replacement is unavailable. Ask Alphonse to check the timing and delivery before creating a new schedule.</p>}
  </>;
}

function Details({ item }: { item: Commitment }) {
  return <details className="cr-details">
    <summary>Details</summary>
    <dl className="cr-facts">
      <dt>Reference</dt><dd title={item.id}>{item.id.slice(0, 12)}</dd>
      <dt>{events[item.last_event] || "Last update"}</dt><dd>{when(item.last_event_at, item.timezone)}</dd>
      {item.due_at && <><dt>Original due time</dt><dd>{when(item.due_at, item.timezone)}</dd></>}
      {item.kind === "schedule" && <><dt>Next run</dt><dd>{item.state === "legacy" || item.impact === "paused" ? "None" : "Unconfirmed"}</dd></>}
    </dl>
    {item.reason !== "provider_accepted" && <p>{item.attempts
      ? "Recorded attempts · " + item.attempts + ". An attempt alone doesn’t prove anything was sent."
      : "No attempt recorded."}</p>}
  </details>;
}

type Selection = { item: Commitment; action?: Action | "new" };
type AttentionChange = { id: string; action: "dismiss" | "restore"; attention: Commitment["attention"] };
type VisibilityChange = { action: "clear" | "restore"; ids: string[] };
const inHistory = (item: Commitment) => item.attention === "dismissed" || (item.attention === "history" && item.cleared);

function RecordGroup({ title, expanded, toggle, children }: {
  title: string; expanded: boolean; toggle: () => void; children: React.ReactNode;
}) {
  return <section className="cr-group cr-fold">
    <button className="wd-text-button" type="button" aria-expanded={expanded} onClick={toggle}>
      <WorkDashboardIcon name="right" />{title}
    </button>
    {expanded && children}
  </section>;
}

export function CommitmentPanel({ review, initial, onChanged, onOpenIntegrations }: {
  review: CommitmentReview; initial?: Commitment; onChanged: () => void; onOpenIntegrations?: (channel: string) => void;
}) {
  const { data, refresh } = review;
  const [selection, setSelection] = useState<Selection | undefined>(initial && { item: initial });
  const [notice, setNotice] = useState("");
  const [dismissed, setDismissed] = useState<Commitment>();
  const [cleared, setCleared] = useState<Commitment[]>([]);
  const [group, setGroup] = useState<"other" | "history" | undefined>(
    initial && !isRisk(initial) ? inHistory(initial) ? "history" : "other" : undefined);
  const [conflict, setConflict] = useState(false);
  const [busy, setBusy] = useState(false);
  const pending = useRef(false);
  const heading = useRef<HTMLHeadingElement>(null);
  const opened = useRef(initial?.id);
  const opener = useRef<HTMLButtonElement>(null);
  const action = selection?.action;
  const selected = selection && data?.items.find(row => row.id === selection.item.id);
  const stale = !!selection && (!selected || selected.version !== selection.item.version
    || selected.visibility_version !== selection.item.visibility_version
    || (action === "new" ? !selected.reminder_request_id : action && !selected.actions.includes(action)));
  const undo = dismissed && data?.items.find(row => row.id === dismissed.id && row.version === dismissed.version && row.attention === "dismissed");
  const clearedVersions = new Map(data?.items.filter(row => row.cleared).map(row => [row.id, row.visibility_version]));
  const canUndoClear = cleared.length > 0 && cleared.every(saved => clearedVersions.get(saved.id) === saved.visibility_version);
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
  }, [selection, notice, stale, !!data, busy]);
  function back() {
    setSelection(undefined);
    setNotice("");
  }
  async function changeVisibility(rows: Commitment[], action: VisibilityChange["action"]) {
    if (pending.current || !rows.length || rows.some(row => row.attention !== "history" || !row.visibility_version)) return;
    pending.current = true;
    setBusy(true);
    const items = rows.map(({ id, visibility_version }) => ({ id, visibility_version }));
    let receipt: VisibilityChange | undefined;
    try {
      receipt = await daemonRequest<VisibilityChange>("owner_commitment_visibility", { action, items });
    } catch { /* Reconcile against the current view even after a dropped reply. */ }
    const current = await refresh();
    const clearing = action === "clear";
    const updated = new Map(current?.items.map(row => [row.id, row]));
    const verified = receipt?.action === action && receipt.ids?.length === items.length && items.every((item, index) => {
      const row = updated.get(item.id);
      return receipt.ids[index] === item.id && row?.attention === "history" && row.cleared === clearing
        && row.visibility_version && row.visibility_version !== item.visibility_version;
    });
    setDismissed(undefined);
    setCleared(verified && clearing ? items.map(item => updated.get(item.id)!) : []);
    setConflict(!verified);
    setNotice(!verified ? "The change couldn’t be verified. Review the latest records before trying again."
      : clearing ? (items.length === 1 ? "Record moved to History." : items.length + " records moved to History.")
        : items.length === 1 ? "Record restored to Other records." : items.length + " records restored to Other records.");
    if (verified) setGroup(!clearing || current?.items.some(row => row.attention === "history" && !row.cleared) ? "other" : undefined);
    setSelection(undefined);
    pending.current = false;
    setBusy(false);
  }
  async function changeAttention(item: Commitment, action: AttentionChange["action"]) {
    if (pending.current) return;
    pending.current = true;
    setBusy(true);
    const expected = action === "dismiss" ? "dismissed" : "active";
    let reply: AttentionChange | undefined;
    try {
      reply = await daemonRequest<AttentionChange>("owner_commitment_attention", {
        id: item.id, version: item.version, action, request_id: crypto.randomUUID().replaceAll("-", ""),
      });
    } catch { /* The write may have reached the daemon. Read back before reporting. */ }
    const current = await refresh();
    const row = current?.items.find(record => record.id === item.id && record.attention === expected);
    const verified = row && reply?.id === item.id && reply.action === action && reply.attention === expected;
    setDismissed(verified && action === "dismiss" ? row : undefined);
    setCleared([]);
    if (verified) setGroup(undefined);
    setConflict(!verified);
    setNotice(!verified ? "The change couldn’t be verified. Check the latest warning before trying again."
      : action === "dismiss" ? "Warning dismissed. Record kept in history." : "Warning restored.");
    setSelection(undefined);
    pending.current = false;
    setBusy(false);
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
    {conflict && notice && <p role="status">{data ? notice : "The change couldn’t be verified."}</p>}
    {(data === null || stale) && <button className="wd-button" onClick={() => { setSelection(undefined); void refresh(); }}>Refresh review</button>}
  </>;
  if (action === "new") return selected && <NewReminderFromReview item={selected} onBack={() => setSelection({ item: selected })}
    onChanged={() => { void refresh(); onChanged(); }} />;
  if (selected) return <section className="cr-detail">
    <h3 tabIndex={-1} ref={heading}>{selected.title}</h3>
    <small>{selected.channel} · {when(selected.due_at || selected.last_event_at, selected.timezone, true)}</small>
    {action ? <p>Earlier delivery is unconfirmed.</p>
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
    </> : <>
      <div className="cr-actions cr-choices">
        {selected.attention === "history" && selected.visibility_version &&
          <button type="button" className="wd-button wd-primary" onClick={() => void changeVisibility([selected], selected.cleared ? "restore" : "clear")}>
            {selected.cleared ? "Restore to review" : "Clear from review"}
          </button>}
        {selected.dismissible && <button type="button" className="wd-button wd-primary" onClick={() => void changeAttention(selected, "dismiss")}>Dismiss warning</button>}
        {selected.attention === "dismissed" && <button type="button" className="wd-button" onClick={() => void changeAttention(selected, "restore")}>Restore warning</button>}
        {selected.reason === "route_unavailable" && onOpenIntegrations &&
          <button type="button" className="wd-button" onClick={() => onOpenIntegrations(selected.channel)}>Check integrations</button>}
        {selected.reminder_request_id && <button type="button" className="wd-button" onClick={() => setSelection({ item: selected, action: "new" })}>
          {selected.can_create_reminder ? "New reminder…" : "View new reminder"}
        </button>}
        {selected.actions.map(choice => choice === "replace" && !selected.replacement ? null :
          <button type="button" className="wd-button" key={choice} onClick={() => { setSelection({ item: selected, action: choice }); }}>
            Preview {choice === "archive" ? "archive" : choice === "cancel" ? "cancellation" : "replacement"}
          </button>)}
      </div>
      <button type="button" className="wd-text-button" onClick={back}>Back to review</button>
      <Details item={selected} />
    </>}
  </section>;
  const { counts, items } = data;
  const active = items.filter(isRisk);
  const other = items.filter(row => row.attention === "history" && !row.cleared);
  const history = items.filter(inHistory);
  const record = (item: Commitment) => <button type="button" className="cr-row" key={item.id}
    ref={item.id === opened.current ? opener : undefined}
    onClick={() => {
      opened.current = item.id;
      setNotice(""); setDismissed(undefined); setCleared([]); setSelection({ item });
    }}>
    <span><strong>{item.title}</strong><small>
      {item.attention === "dismissed" && "Warning dismissed · "}
      {labelFor(item) !== "History" && labelFor(item) + " · "}
      {item.channel} · {when(item.due_at || item.last_event_at, item.timezone, true)}
    </small></span>
    <WorkDashboardIcon name="right" />
  </button>;
  return <>
    <h3 tabIndex={-1} ref={heading}>Schedules and notices</h3>
    {notice && (!dismissed || undo) && (!cleared.length || canUndoClear) && <div className={conflict ? "wd-question-confirmation" : "cr-plan cr-result"}>
      <p role="status">{notice}</p>
      {undo && <button type="button" className="wd-text-button" onClick={() => void changeAttention(undo, "restore")}>Undo</button>}
      {canUndoClear && <button type="button" className="wd-text-button" onClick={() => void changeVisibility(cleared, "restore")}>Undo</button>}
    </div>}
    <p>{review.risks ? "These records don’t block unrelated work. Review one to see your options." : "No schedules or notices need review."}</p>
    {!!active.length && <section className="cr-group"><h3>Needs attention ({active.length})</h3>{active.map(record)}</section>}
    {!!other.length && <RecordGroup title="Other records" expanded={group === "other"}
      toggle={() => setGroup(group === "other" ? undefined : "other")}>
      {other.every(row => row.visibility_version) && <div className="cr-bulk">
        <p>Move {other.length === 1 ? "this record" : "these records"} to History. Warnings and schedules stay unchanged.</p>
        <button type="button" className="wd-button" onClick={() => void changeVisibility(other, "clear")}>
          {other.length === 1 ? "Clear from review" : "Clear all " + other.length}
        </button>
      </div>}
      {other.map(record)}
    </RecordGroup>}
    {!!(history.length || data.history.length) && <RecordGroup title="History" expanded={group === "history"}
      toggle={() => setGroup(group === "history" ? undefined : "history")}>
      {history.map(record)}
      {!!data.history.length && <details><summary>Resolution history ({counts.resolved} resolved)</summary>
        {data.history.map(row => <p key={row.id}><strong>{row.title}</strong> · {row.status} · {when(row.resolved_at, "UTC")}</p>)}
      </details>}
    </RecordGroup>}
  </>;
}
