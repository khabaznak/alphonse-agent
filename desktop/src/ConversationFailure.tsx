import ReactMarkdown from "react-markdown";
import type { FailureRecovery, ScheduleFailure } from "./conversationFailures";
import { ownerReadbackCopy } from "./ownerReadbackCopy";
import { ownerActionLimitCopy } from "./ownerConversation";

/** A blocked request can still provide a conversational next step. */
export function ConversationFailureRecovery({ recovery, actionLimitReached }: { recovery: FailureRecovery; actionLimitReached?: boolean }) {
  const limitCopy = actionLimitReached ? ownerActionLimitCopy(recovery.language) : undefined;
  return <article className="message assistant conversation-message conversation-failure-recovery" aria-label="Alphonse" lang={recovery.language}>
    <div className="conversation-failure-speaker" aria-hidden="true">Alphonse</div>
    <div className="message-markdown" dir="auto">
      {limitCopy && <p lang={limitCopy.language}><strong>{limitCopy.reached}</strong></p>}
      <ReactMarkdown allowedElements={["p", "ol", "ul", "li", "strong", "em", "br"]} unwrapDisallowed skipHtml>{recovery.reply}</ReactMarkdown>
      {limitCopy && <p lang={limitCopy.language}>{limitCopy.continueChecks}</p>}
    </div>
    {recovery.activity && <details className="conversation-failure-activity" dir="auto">
      <summary>{recovery.activity.label}</summary>
      <ul><li>{recovery.activity.detail}</li></ul>
    </details>}
  </article>;
}

export function ConversationReadbackStatus({ recoveryTriggerId, onReviewRecovery }: {
  recoveryTriggerId: string;
  onReviewRecovery?: () => void;
}) {
  const { language, title, guidance, review } = ownerReadbackCopy();
  return <section className="conversation-readback-status" aria-label={title} lang={language}>
    <div role="status"><strong>{title}</strong><p>{guidance}</p></div>
    {onReviewRecovery && <button type="button" id={recoveryTriggerId} onClick={onReviewRecovery}>{review}</button>}
  </section>;
}

/** An interrupted action can have a durable status without a preserved result. */
export function ConversationUnconfirmedAction({ recoveryTriggerId, onReviewRecovery }: {
  recoveryTriggerId: string;
  onReviewRecovery?: () => void;
}) {
  const desktopLocale = typeof navigator === "undefined" ? "en" : navigator.language;
  const language = desktopLocale?.split("-")[0].toLowerCase() === "es" ? "es" : "en";
  const copy = language === "es" ? {
    title: "Resultado de la acción sin confirmar",
    guidance: "Es posible que la acción se haya realizado. Revisa el dispositivo o servicio correspondiente antes de volver a intentarlo.",
    review: "Revisar el estado de la solicitud",
  } : {
    title: "Action outcome unconfirmed",
    guidance: "An action may have happened. Check the relevant device or service before trying again.",
    review: "Review request status",
  };
  return <section className="conversation-failure" aria-label={copy.title} lang={language}>
    <strong>{copy.title}</strong>
    <p>{copy.guidance}</p>
    {onReviewRecovery && <div className="conversation-failure-actions">
      <button type="button" id={recoveryTriggerId} onClick={onReviewRecovery}>{copy.review}</button>
    </div>}
  </section>;
}

/** Dismissal collapses the notice without changing the request or recovery state. */
export function ConversationScheduleFailure({ reason, onViewWorkLog }: {
  reason: ScheduleFailure;
  onViewWorkLog?: () => void;
}) {
  const locale = typeof navigator === "undefined" ? "en" : navigator.language;
  const language = locale?.split("-")[0].toLowerCase() === "es" ? "es" : "en";
  const copy = language === "es" ? {
    title: "No se programó la tarea",
    supplied: "Tu solicitud incluye una fecha y una hora. No pude programar la tarea con esos datos.",
    unresolved: "No pude confirmar una fecha y una hora válidas para esta tarea.",
    activity: "Revisar la actividad registrada",
  } : {
    title: "Task wasn’t scheduled",
    supplied: "Your request includes a date and time. I couldn’t form a valid schedule from it.",
    unresolved: "I couldn’t verify a valid date and time for this task.",
    activity: "Review recorded activity",
  };
  return <section className="conversation-failure" aria-label={copy.title} lang={language}>
    <div role="status">
      <strong>{copy.title}</strong>
      <p>{reason === "supplied_time_unusable" ? copy.supplied : copy.unresolved}</p>
    </div>
    {onViewWorkLog && <div className="conversation-failure-actions">
      <button type="button" onClick={onViewWorkLog}>{copy.activity}</button>
    </div>}
  </section>;
}

export function ConversationFailure({ message, dismissed, onDismissedChange, onReviewRecovery, onOpenModelSettings, onDraftQuestion, onViewWorkLog, recoveryTriggerId, hasWorkLog = false }: {
  message: string; dismissed: boolean; onDismissedChange: (dismissed: boolean) => void;
  onReviewRecovery?: () => void;
  onOpenModelSettings?: () => void;
  onDraftQuestion?: () => void;
  onViewWorkLog?: () => void;
  hasWorkLog?: boolean;
  recoveryTriggerId?: string;
}) {
  return <section className="conversation-failure" aria-label="Request failed">
    {!dismissed ? <>
      <strong>Alphonse could not complete this request</strong>
      <p>{message}</p>
      <p>You can continue the conversation below.</p>
      {!onReviewRecovery && !onOpenModelSettings && !onDraftQuestion && !onViewWorkLog && <p>No recovery action is available here.</p>}
      <div className="conversation-failure-actions">
        {onOpenModelSettings && <button type="button" onClick={onOpenModelSettings}>Open model settings</button>}
        <button type="button" onClick={() => onDismissedChange(true)}>Dismiss notice</button>
      </div>
      <details className="conversation-failure-details">
        <summary>More about this request</summary>
        <p>The available record may not show everything that happened. If the request involved a change, its effects may be unconfirmed; check the relevant service or device before trying that change again.</p>
        {hasWorkLog && <p>Recorded activity may provide more context; it is not proof of an action’s effects.</p>}
        <div className="conversation-failure-actions">
          {onReviewRecovery && <button id={recoveryTriggerId} type="button" onClick={onReviewRecovery}>Review request status</button>}
          {onViewWorkLog && <button type="button" onClick={onViewWorkLog}>Review recorded activity</button>}
          {onDraftQuestion && <button type="button" onClick={onDraftQuestion}>Reference this failed request in draft</button>}
        </div>
      </details>
    </> : <button type="button" onClick={() => onDismissedChange(false)}>Request failed · View details</button>}
  </section>;
}
