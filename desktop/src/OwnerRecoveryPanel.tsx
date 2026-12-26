import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { triageOwnerRecovery, decodeOwnerDeferral, formatOwnerDeferralTime, ownerDeferralCopy, ownerRecoveryBatchSize, type OwnerRecoveryItem } from "./ownerRecovery";
import type { OwnerRequest } from "./ownerConversation";
import { ConversationWorkLog } from "./ConversationWorkLog";
import { ownerReadbackCopy } from "./ownerReadbackCopy";
import "./ownerRecoveryPanel.css";

const labels: Record<string, string> = {
  pending: "Pending or in progress",
  ready: "An answer is ready",
  failed: "Request failed",
  started_unconfirmed: "Answer delivery is unconfirmed",
  action_unconfirmed: "An action may have happened; its result is unknown",
  telegram_delivery_unconfirmed: "Telegram delivery is unconfirmed",
  telegram_reply_unavailable: "No Telegram reply was recorded",
  telegram_reconciliation_required: "Telegram accepted the response; saving its history is unconfirmed",
  effect_committed: "The scheduled task was cancelled; the response is unavailable",
  unavailable: "Result unavailable",
  continuation_declined: "You chose not to continue",
  continuation_accepted: "Continuation accepted; waiting for the worker",
  continuation_expired: "Continuation expired before the worker resumed",
};

const noStopStatuses = new Set(["action_unconfirmed", "telegram_delivery_unconfirmed", "telegram_reply_unavailable", "telegram_reconciliation_required", "effect_committed"]);

function RequestCard({ item, ordinal, stopping, actionsEnabled, onStop, onShow, workLogRequest, timezone, workLogHistoryRevision, selection, action }: {
  action?: React.ReactNode;
  item: OwnerRecoveryItem; ordinal: number; stopping: string; actionsEnabled: boolean; onStop: (id: string) => void; onShow: (id: string) => void; workLogRequest?: OwnerRequest;
  timezone: string;
  workLogHistoryRevision?: number;
  selection?: { checked: boolean; disabled: boolean; onSelect: (checked: boolean) => void; onTriage: () => void };
}) {
  const [confirming, setConfirming] = useState(false);
  const cardRef = useRef<HTMLLIElement>(null);
  const stopButtonRef = useRef<HTMLButtonElement>(null);
  const confirmationHeadingRef = useRef<HTMLHeadingElement>(null);
  const wasConfirming = useRef(false);
  const focusInConfirmation = useRef(false);
  const restoreStopFocus = useRef(false);
  const title = item.prompt || "Untitled request";
  const isTelegram = item.channel === "telegram" || item.status.startsWith("telegram_");
  const channel = isTelegram ? "Telegram" : "Desktop";
  const requestedAt = item.requested_at && new Date(item.requested_at).toLocaleString(undefined, {
    month: "short", day: "numeric", year: "numeric", hour: "numeric", minute: "2-digit", second: "2-digit", timeZone: timezone,
  });
  const requestLabel = `${title}, ${channel}${requestedAt ? `, ${requestedAt}` : ""}, request ${ordinal}`;
  const canShow = actionsEnabled && !item.dismissed && item.status === "ready" && !item.can_abandon;
  const deferral = item.status === "deferred" ? decodeOwnerDeferral(item) : undefined;
  const parked = deferral ? ownerDeferralCopy() : undefined;
  const readback = item.status === "pending" && item.can_cancel_active === true ? ownerReadbackCopy() : undefined;
  const actionCopy = readback ?? parked;
  // The server remains authoritative and rechecks eligibility during the action.
  const canStop = actionsEnabled && !item.dismissed && (readback || item.can_abandon) && !noStopStatuses.has(item.status)
    && (item.status !== "deferred" || deferral !== undefined);
  const showConfirmation = canStop && confirming;
  useEffect(() => {
    if (showConfirmation && !wasConfirming.current) {
      confirmationHeadingRef.current?.focus();
    } else if (!showConfirmation && wasConfirming.current) {
      if (restoreStopFocus.current && canStop) stopButtonRef.current?.focus();
      else if (!canStop && focusInConfirmation.current) cardRef.current?.focus();
      restoreStopFocus.current = false;
      focusInConfirmation.current = false;
    }
    wasConfirming.current = showConfirmation;
    if (confirming && !canStop) setConfirming(false);
  }, [showConfirmation, canStop, confirming]);
  const status = actionCopy?.title ?? (item.status === "ready" && item.can_abandon
    ? "Answer unavailable; request expired" : (labels[item.status] || "Outcome unavailable"));
  const statusId = `owner-recovery-status-${item.message_id}`;
  const detailsId = `owner-recovery-details-${item.message_id}`;
  const delivery = item.status === "telegram_delivery_unconfirmed";
  const spanish = delivery && typeof navigator !== "undefined" && navigator.language?.split("-")[0] === "es";
  const deliveryGuidance = item.reminder_due_at
    ? spanish ? "Revisa el chat y, si aún hace falta, pon una alarma de respaldo. El aviso no se repetirá automáticamente."
      : "Check the chat and set a backup alarm if still needed. The reminder will not be sent again automatically."
    : spanish ? "Revisa el chat antes de volver a preguntar. La respuesta no se enviará de nuevo automáticamente."
      : "Check the chat before asking again. The response may have been sent. It will not be sent again automatically.";
  const description = readback?.guidance ?? (item.status === "action_unconfirmed"
      ? "Check the relevant device or service before trying again."
    : delivery
      ? deliveryGuidance
      : item.status === "telegram_reconciliation_required"
        ? "The response will not be sent again automatically."
        : item.status === "pending" && !canStop
          ? "Alphonse may still be working, or this request cannot be stopped safely here."
          : item.status === "started_unconfirmed"
            ? "An answer may already have been shown; its delivery is not confirmed."
            : item.status === "continuation_declined"
              ? "Earlier work remains recorded."
              : item.status === "continuation_expired"
                ? "Earlier activity is still in history."
                : "");
  return <li ref={cardRef} className="owner-request-card" id={`owner-recovery-${item.message_id}`} tabIndex={-1}
    aria-labelledby={`owner-recovery-prompt-${item.message_id}`} aria-describedby={description || deferral ? `${statusId} ${detailsId}` : statusId}
    data-selectable={Boolean(selection)} data-selected={selection?.checked || undefined}>
    {selection && <label className="owner-request-checkbox">
      <input type="checkbox" aria-label={`Select ${requestLabel}`} checked={selection.checked} disabled={selection.disabled}
        onChange={event => selection.onSelect(event.currentTarget.checked)} />
    </label>}
    <div className="owner-request-card-main">
      <h3 id={`owner-recovery-prompt-${item.message_id}`}>{title}</h3>
      <p className="owner-request-meta">{channel}{item.requested_at && <> · <time dateTime={item.requested_at}>{requestedAt}</time></>}</p>
      {Array.from(item.prompt).length >= 240 && <p className="owner-request-excerpt-note">Request text may be shortened.</p>}
      <p className="owner-request-status" id={statusId}><strong lang={spanish ? "es" : actionCopy?.language}>
        {spanish ? "Envío por Telegram sin confirmar" : status}</strong>
        {item.reminder_due_at && <> · {spanish ? "Programado para" : "Due"} <time dateTime={item.reminder_due_at}>
          {formatOwnerDeferralTime(item.reminder_due_at, timezone, spanish ? "es" : "en")}</time></>}</p>
      {description && <p id={detailsId} lang={spanish ? "es" : readback?.language}>{description}</p>}
      {deferral && parked && <div id={detailsId} lang={parked.language}>
        <p><time dateTime={deferral.resume_at}>{formatOwnerDeferralTime(deferral.resume_at, timezone, parked.language)}</time></p>
        <p><strong>{parked.condition}</strong><br /><span dir="auto">{deferral.condition}</span></p>
      </div>}
      {item.committed_effect && <p>Scheduled task: {item.committed_effect.name}.{item.committed_effect.execution_may_have_started && " The task may already have started."}</p>}
    </div>
    <div className="owner-request-card-actions">
      {action}
      {selection && <button type="button" className="wd-button owner-recovery-row-action" disabled={!actionsEnabled}
        aria-disabled={selection.disabled} aria-label={`${item.dismissed ? "Restore" : "Dismiss"} ${requestLabel}`}
        onClick={selection.onTriage}>{item.dismissed ? "Restore" : "Dismiss"}</button>}
      {canShow && <button type="button" disabled={Boolean(stopping)} aria-label={`Show answer for request ${ordinal}: ${title}`} onClick={() => onShow(item.message_id)}>Show answer</button>}
      {canStop && !confirming && <button ref={stopButtonRef} type="button" disabled={Boolean(stopping)} lang={actionCopy?.language} aria-label={`${actionCopy?.stop ?? `Stop request ${ordinal}`}: ${title}`} onClick={() => setConfirming(true)}>{actionCopy?.stop ?? "Stop request"}</button>}
    </div>
    {workLogRequest && !isTelegram && <ConversationWorkLog request={workLogRequest} messageId={item.message_id} historyRevision={workLogHistoryRevision} active={false} summary="Review recorded activity" showEvidenceLimits labelContextId={`owner-recovery-prompt-${item.message_id}`} />}
    {showConfirmation && <div className="owner-request-confirmation" role="group" lang={actionCopy?.language} aria-label={`${actionCopy?.confirm ?? `Confirm stopping request ${ordinal}`}: ${title}`}
      onFocusCapture={() => { focusInConfirmation.current = true; }}
      onBlurCapture={(event) => { if (event.relatedTarget && !event.currentTarget.contains(event.relatedTarget as Node)) focusInConfirmation.current = false; }}>
      <h4 ref={confirmationHeadingRef} tabIndex={-1}>{actionCopy?.confirm ?? "Stop this request?"}</h4>
      <p>{actionCopy?.consequence ?? "Stopping prevents Alphonse from continuing this request. Earlier records are kept; anything that may already have happened is not undone. An answer may already have been shown."}</p>
      <div className="owner-request-confirmation-actions">
        <button type="button" disabled={Boolean(stopping)} aria-label={`${actionCopy?.stop ?? `Confirm stop request ${ordinal}`}: ${title}`} onClick={() => onStop(item.message_id)}>{stopping === item.message_id ? (actionCopy?.busy ?? "Stopping…") : (actionCopy?.stop ?? "Stop request")}</button>
        <button type="button" disabled={Boolean(stopping)} aria-label={`${actionCopy?.keep ?? `Keep request ${ordinal}`}: ${title}`} onClick={() => { restoreStopFocus.current = true; setConfirming(false); }}>{actionCopy?.keep ?? "Keep request"}</button>
      </div>
    </div>}
  </li>;
}

export function OwnerRequestRecovery({ item, actionsEnabled, stopping, notice, timezone, onStop, onShow }: {
  item?: OwnerRecoveryItem;
  actionsEnabled: boolean;
  stopping: string;
  notice?: string;
  timezone: string;
  onStop: (messageId: string) => void;
  onShow: (messageId: string) => void;
}) {
  const disclosure = useRef<HTMLDetailsElement>(null);
  const receipt = useRef<HTMLParagraphElement>(null);
  const stopInitiator = useRef<Element | null>(null);
  useLayoutEffect(() => {
    if (!notice || stopping) return;
    const initiator = stopInitiator.current;
    stopInitiator.current = null;
    const focused = document.activeElement;
    if (initiator && (focused === initiator || (!initiator.isConnected && focused === document.body))) {
      if (disclosure.current) disclosure.current.open = true;
      receipt.current?.focus();
    }
  }, [notice, stopping]);
  return <details ref={disclosure} className="conversation-failure-details">
    <summary>Request status</summary>
    {notice && <p ref={receipt} role="status" tabIndex={-1}>{notice}</p>}
    {item && <ul className="owner-request-list"><RequestCard item={item} ordinal={1} actionsEnabled={actionsEnabled}
      stopping={stopping} timezone={timezone} onStop={id => {
        const focused = document.activeElement;
        stopInitiator.current = disclosure.current?.contains(focused) ? focused : null;
        onStop(id);
      }} onShow={onShow} /></ul>}
  </details>;
}

export function focusOwnerRecovery(messageId: string): boolean {
  const target = document.getElementById(`owner-recovery-${messageId}`);
  if (!target) return false;
  let parent = target.parentElement;
  while (parent) { if (parent instanceof HTMLDetailsElement) parent.open = true; parent = parent.parentElement; }
  target.focus();
  return document.activeElement === target;
}

export function focusConversationRequest(messageId: string): boolean {
  const target = document.getElementById(`owner-recovery-trigger-${messageId}`) || document.getElementById("conversation-timeline");
  if (!target) return false;
  let parent = target.parentElement;
  while (parent) { if (parent instanceof HTMLDetailsElement) parent.open = true; parent = parent.parentElement; }
  target.focus();
  return document.activeElement === target;
}

export function OwnerRecovery({ items, stopping, actionsEnabled = true, timezone = "UTC", keepReturnOnEmpty, onStop, onShow, onReturnToConversation, workLogRequest, workLogHistoryRevision, onTriage, focusMessageId, onFocusChange }: {
  items: OwnerRecoveryItem[];
  stopping: string;
  actionsEnabled?: boolean;
  timezone?: string;
  keepReturnOnEmpty?: boolean;
  onStop: (id: string) => void;
  onShow: (id: string) => void;
  onReturnToConversation?: () => void;
  workLogRequest?: OwnerRequest;
  workLogHistoryRevision?: number;
  onTriage?: (ids: string[], dismissed: boolean) => Promise<void>;
  focusMessageId?: string;
  onFocusChange?: (id: string) => void;
}) {
  const [view, setView] = useState<"review" | "dismissed">("review");
  const [page, setPage] = useState(0);
  const [selected, setSelected] = useState(new Set<string>());
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState<{ ids: string[]; dismissed: boolean }>();
  const [error, setError] = useState("");
  const inFlight = useRef(false);
  const selectVisible = useRef<HTMLInputElement>(null);
  const revisionStatus = useRef<HTMLParagraphElement>(null);
  const undoButton = useRef<HTMLButtonElement>(null);
  const focusResult = useRef(false);
  const showingDismissed = view === "dismissed";
  const unique = [...new Map(items.map(item => [item.message_id, item])).values()];
  const active = unique.filter(item => !item.dismissed);
  const dismissed = unique.filter(item => item.dismissed);

  // Surface possible effects first without changing the order within each group.
  const important = active.filter(item => item.can_cancel_active || noStopStatuses.has(item.status)
    || item.status === "started_unconfirmed" || (item.status === "ready" && !item.can_abandon));
  const deferred = active.filter(item => item.status === "deferred");
  const earlier = active.filter(item => item.status !== "deferred" && !important.includes(item));
  const reviewRows = showingDismissed ? dismissed : important;
  const lastPage = Math.max(0, Math.ceil(reviewRows.length / ownerRecoveryBatchSize) - 1);
  const pageIndex = Math.min(page, lastPage);
  const visible = reviewRows.slice(pageIndex * ownerRecoveryBatchSize, (pageIndex + 1) * ownerRecoveryBatchSize);
  const eligible = onTriage ? visible.filter(item => item.can_dismiss || item.dismissed).map(item => item.message_id) : [];
  const chosen = eligible.filter(id => selected.has(id));
  const allVisibleSelected = eligible.length > 0 && chosen.length === eligible.length;
  const triageDisabled = !actionsEnabled || busy;
  const target = focusMessageId && unique.find(item => item.message_id === focusMessageId);
  const targetView = target ? (target.dismissed ? "dismissed" : "review") : undefined;
  const targetPage = target ? Math.floor(Math.max(0, (target.dismissed ? dismissed : important).indexOf(target)) / ownerRecoveryBatchSize) : 0;

  useEffect(() => {
    if (!focusMessageId || !targetView) return;
    if (view !== targetView || pageIndex !== targetPage) {
      setView(targetView);
      setPage(targetPage);
      setSelected(new Set());
      return;
    }
    const frame = window.requestAnimationFrame(() => {
      if (focusOwnerRecovery(focusMessageId)) onFocusChange?.("");
    });
    return () => window.cancelAnimationFrame(frame);
  }, [focusMessageId, targetView, targetPage, view, pageIndex, onFocusChange]);
  useLayoutEffect(() => {
    if (selectVisible.current) selectVisible.current.indeterminate = chosen.length > 0 && !allVisibleSelected;
  }, [chosen.length, allVisibleSelected]);
  useLayoutEffect(() => {
    if (!focusResult.current) return;
    focusResult.current = false;
    (undoButton.current || revisionStatus.current)?.focus({ preventScroll: true });
  }, [notice]);
  useEffect(() => {
    setSelected(current => {
      if (!current.size) return current;
      const remaining = eligible.filter(id => current.has(id));
      return remaining.length === current.size ? current : new Set(remaining);
    });
  });

  function chooseView(next: typeof view) {
    setView(next);
    setPage(0);
    setSelected(new Set());
  }

  async function changeTriage(ids: string[], nextDismissed: boolean) {
    if (!onTriage || !actionsEnabled || inFlight.current || !ids.length) return;
    const origin = document.activeElement;
    inFlight.current = true;
    setBusy(true);
    setError("");
    try {
      await onTriage(ids, nextDismissed);
      focusResult.current = document.activeElement === origin || document.activeElement === document.body;
      setNotice({ ids, dismissed: nextDismissed });
      setSelected(current => new Set([...current].filter(id => !ids.includes(id))));
    } catch {
      setError(nextDismissed ? "Could not confirm dismissal. Check earlier work and try again." : "Could not confirm restore. Check earlier work and try again.");
    } finally {
      inFlight.current = false;
      setBusy(false);
    }
  }

  const renderCard = (item: OwnerRecoveryItem) => <RequestCard key={item.message_id} item={item} ordinal={unique.indexOf(item) + 1}
    stopping={stopping} actionsEnabled={actionsEnabled} onStop={onStop} onShow={onShow} workLogRequest={workLogRequest} timezone={timezone}
    workLogHistoryRevision={workLogHistoryRevision}
    selection={eligible.includes(item.message_id) ? {
      checked: selected.has(item.message_id),
      disabled: triageDisabled,
      onSelect: checked => setSelected(current => {
        const next = new Set(current);
        if (checked) next.add(item.message_id);
        else next.delete(item.message_id);
        return next;
      }),
      onTriage: () => void changeTriage([item.message_id], !showingDismissed),
    } : undefined} />;
  const undoIds = notice?.dismissed && notice.ids.some(id => dismissed.some(item => item.message_id === id)) ? notice.ids : [];
  const action = showingDismissed ? "Restore" : "Dismiss";

  if (!onTriage && !items.length) return keepReturnOnEmpty && onReturnToConversation
    ? <button type="button" onClick={onReturnToConversation}>Back to conversation</button> : null;

  return <section aria-label="Earlier requests" className="owner-recovery">
    <div className="owner-recovery-nav">
      {onTriage && <div className="owner-recovery-switch" role="group" aria-label="Request view">
        <button type="button" className="wd-button" aria-pressed={!showingDismissed} onClick={() => chooseView("review")}>Needs review</button>
        <button type="button" className="wd-button" aria-pressed={showingDismissed} onClick={() => chooseView("dismissed")}>
          Dismissed{dismissed.length > 0 && ` (${dismissed.length})`}
        </button>
      </div>}
      {onReturnToConversation && <button className="wd-text-button" type="button" onClick={onReturnToConversation}>Back to conversation</button>}
    </div>
    {onTriage && (important.some(item => item.can_dismiss) || dismissed.length > 0) &&
      <p className="owner-recovery-intro">Dismissal clears the review flag and keeps the request, outcome, and activity in history.</p>}
    {!onTriage && active.length > 0 && !deferred.length && <p>Alphonse will not retry them automatically.</p>}
    <div className="owner-recovery-tools">
      <div className="owner-recovery-feedback">
        <p role="status" id="owner-recovery-status" tabIndex={-1} ref={revisionStatus}>
          {notice && `${notice.ids.length} ${notice.ids.length === 1 ? "request" : "requests"} ${notice.dismissed ? "dismissed" : "restored"}.`}
        </p>
        {undoIds.length > 0 && <button type="button" className="wd-text-button" ref={undoButton} aria-disabled={triageDisabled}
          aria-describedby="owner-recovery-status" onClick={() => void changeTriage(undoIds, false)}>Undo</button>}
      </div>
      {error && <p role="alert" className="owner-recovery-error">{error}</p>}
      {eligible.length > 0 && <div className="owner-recovery-selection" role="group" aria-label="Bulk review actions">
        <label><input ref={selectVisible} type="checkbox" checked={allVisibleSelected} disabled={triageDisabled}
          onChange={event => setSelected(new Set(event.currentTarget.checked ? eligible : []))} /> Select visible</label>
        <button type="button" className="wd-button" disabled={triageDisabled || chosen.length === 0}
          onClick={() => void changeTriage(chosen, !showingDismissed)}>{action} selected{chosen.length > 0 && ` (${chosen.length})`}</button>
      </div>}
    </div>
    {visible.length > 0 && <ul className="owner-request-list" aria-label={showingDismissed ? "Dismissed requests" : "Requests to review"}>{visible.map(renderCard)}</ul>}
    {actionsEnabled && !(showingDismissed ? dismissed : active).length &&
      <p className="owner-recovery-empty">{showingDismissed ? "No dismissed requests." : "No requests need review."}</p>}
    {lastPage > 0 && <div className="owner-recovery-pages">
      <button type="button" className="wd-button" disabled={busy || pageIndex === 0}
        onClick={() => { setPage(pageIndex - 1); setSelected(new Set()); }}>Previous</button>
      <span>Page {pageIndex + 1} of {lastPage + 1}</span>
      <button type="button" className="wd-button" disabled={busy || pageIndex === lastPage}
        onClick={() => { setPage(pageIndex + 1); setSelected(new Set()); }}>Next</button>
    </div>}
    {!showingDismissed && deferred.length > 0 && <><h3>Deferred requests</h3><ul className="owner-request-list">{deferred.map(renderCard)}</ul></>}
    {!showingDismissed && earlier.length > 0 && <details><summary>Other earlier requests ({earlier.length})</summary><ul className="owner-request-list">{earlier.map(renderCard)}</ul></details>}
  </section>;
}


/** A scheduled send has no matching inbound message in the timeline. */
export function ReminderDeliveryNotice({ item, timezone, request, refresh }: {
  item: OwnerRecoveryItem; timezone: string; request: OwnerRequest; refresh: () => Promise<void>;
}) {
  const [busy, setBusy] = useState(false);
  const [failed, setFailed] = useState(false);
  async function change() {
    if (busy) return;
    setBusy(true);
    setFailed(false);
    try {
      await triageOwnerRecovery(request, [item.message_id], item.dismissed ? { dismissed: false }
        : { dismissed: true, expectedStatuses: { [item.message_id]: item.status } });
      await refresh();
    } catch {
      setFailed(true);
    } finally {
      setBusy(false);
    }
  }
  const spanish = typeof navigator !== "undefined" && navigator.language?.split("-")[0] === "es";
  const action = <button type="button" className="secondary" disabled={busy} onClick={change}>
    {spanish ? (item.dismissed ? "Restaurar aviso" : "Descartar aviso") : (item.dismissed ? "Restore notice" : "Dismiss notice")}
  </button>;
  return <div className="reminder-delivery-notice">
    {item.dismissed ? <div role="status">{spanish ? "Aviso descartado." : "Reminder notice dismissed."} {action}</div>
      : <ul className="owner-request-list"><RequestCard item={item} ordinal={1} actionsEnabled stopping=""
          timezone={timezone} onStop={() => {}} onShow={() => {}} action={item.can_dismiss && action} /></ul>}
    {failed && <p role="alert">{spanish ? "No se pudo actualizar el aviso. Revisa su estado antes de volver a intentarlo."
      : "Could not update this notice. Check its current status before trying again."}</p>}
  </div>;
}
