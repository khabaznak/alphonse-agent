import ReactMarkdown from "react-markdown";
import type { FailureRecovery, ScheduleFailure } from "./conversationFailures";
import { ownerReadbackCopy } from "./ownerReadbackCopy";
import { ownerActionLimitCopy, ownerEffortLimitCopy } from "./ownerConversation";

/** A blocked request can still provide a conversational next step. */
export function ConversationFailureRecovery({ recovery, failureCode }: { recovery: FailureRecovery; failureCode?: string }) {
  const limitCopy = failureCode === "action_limit" ? ownerActionLimitCopy(recovery.language) : undefined;
  const effortLimit = ownerEffortLimitCopy(failureCode, recovery.language);
  return <article className="message assistant conversation-message conversation-failure-recovery" aria-label="Alphonse" lang={recovery.language}>
    <div className="conversation-failure-speaker" aria-hidden="true">Alphonse</div>
    <div className="message-markdown" dir="auto">
      {limitCopy && <p lang={limitCopy.language}><strong>{limitCopy.reached}</strong></p>}
      {effortLimit && <p lang={effortLimit.language}><strong>{effortLimit.message}</strong></p>}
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

/** A verified scheduling outcome stays with the reply that produced it. */
export function ConversationScheduleFailure({ reason, onReplyWithTime, onReviewSchedules, onViewWorkLog }: {
  reason: ScheduleFailure;
  onReplyWithTime?: () => void;
  onReviewSchedules?: () => void;
  onViewWorkLog?: () => void;
}) {
  const locale = typeof navigator === "undefined" ? "en" : navigator.language;
  const language = locale?.split("-")[0].toLowerCase() === "es" ? "es" : "en";
  const copy = language === "es" ? {
    title: "No se programó la tarea",
    supplied_time_unusable: "Tu solicitud incluye una fecha y una hora. No pude programar la tarea con esos datos.",
    time_unresolved: "No pude confirmar una fecha y una hora válidas para esta tarea.",
    reply_time_unresolved: "Esta respuesta dejó pendiente la fecha o la hora exacta. No programé la tarea con ella.",
    reply_question_consumed: "No programé otra tarea con esta respuesta.",
    reply_question_stale: "No pude verificar la pregunta anterior y no actué a partir de esta respuesta. Envía un mensaje nuevo con la solicitud completa y los detalles que quieres añadir.",
    consumed: "Esta pregunta ya dio lugar a una tarea programada",
    stale: "Ya no puedes responder a esta pregunta",
    reply: "Responder con una fecha y hora",
    schedules: "Revisar tareas programadas",
    activity: "Revisar la actividad registrada",
  } : {
    title: "Task wasn’t scheduled",
    supplied_time_unusable: "Your request includes a date and time. I couldn’t form a valid schedule from it.",
    time_unresolved: "I couldn’t verify a valid date and time for this task.",
    reply_time_unresolved: "This reply didn’t specify an exact date and time. I didn’t schedule the task from this reply.",
    reply_question_consumed: "I didn’t create another schedule from this reply.",
    reply_question_stale: "I couldn’t verify the earlier question and didn’t act on this reply. Send a new message with the full request and the details you want to add.",
    consumed: "This question already led to a schedule",
    stale: "You can no longer reply to this question",
    reply: "Reply with a date and time",
    schedules: "Review schedules",
    activity: "Review recorded activity",
  };
  const title = reason === "reply_question_consumed" ? copy.consumed
    : reason === "reply_question_stale" ? copy.stale : copy.title;
  return <section className="conversation-failure" aria-label={title} lang={language}>
    <div role="status">
      <strong>{title}</strong>
      <p>{copy[reason]}</p>
    </div>
    {(onReplyWithTime || onReviewSchedules || onViewWorkLog) && <div className="conversation-failure-actions">
      {onReplyWithTime && <button type="button" onClick={onReplyWithTime}>{copy.reply}</button>}
      {onReviewSchedules && <button type="button" onClick={onReviewSchedules}>{copy.schedules}</button>}
      {onViewWorkLog && <button type="button" onClick={onViewWorkLog}>{copy.activity}</button>}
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
