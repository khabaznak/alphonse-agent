import type { PartialReport, PartialReportRow } from "./conversationFailures";

const words = {
  en: {
    heading: "What I could verify",
    interrupted: "I couldn’t finish this request.",
    model: "I couldn’t get a model response to finish this request.",
    time: "This request reached its time limit before I could finish.",
    gmail: "Gmail", calendar: "Google Calendar",
    configured: "enabled connections in settings",
    empty: "I found no enabled integrations in settings.",
    withheld: "Some earlier evidence is unavailable.",
    denied: "A check was blocked before it ran.",
    pending: "The check was pending when work stopped.",
    incomplete: "The check returned limited results.",
    failed: "The check couldn’t be verified.",
    confirmed: "The read completed.",
    busy: "Calendar credentials were busy when I checked.",
    renewal: "Access needed renewal when I checked.",
    reconnect: "Access needed to be reconnected when I checked.",
    messages: "unread messages at the time of the check",
    threads: "unread threads at the time of the check",
    open: "Checks still open or unverified",
    uncertain: "An action may have started. Its outcome is unconfirmed.",
    integrations: "Open Integrations",
  },
  es: {
    heading: "Lo que pude verificar",
    interrupted: "No pude terminar esta solicitud.",
    model: "No pude obtener una respuesta del modelo para terminar la solicitud.",
    time: "La solicitud alcanzó su límite de tiempo antes de que pudiera terminarla.",
    gmail: "Gmail", calendar: "Calendario de Google",
    configured: "conexiones habilitadas en Ajustes",
    empty: "No encontré integraciones habilitadas en Ajustes.",
    withheld: "Parte de la evidencia anterior ya no está disponible.",
    denied: "Una comprobación se bloqueó antes de ejecutarse.",
    pending: "La comprobación seguía pendiente cuando se interrumpió el trabajo.",
    incomplete: "La comprobación devolvió resultados limitados.",
    failed: "No pude verificar el resultado de la comprobación.",
    confirmed: "La lectura se completó.",
    busy: "Las credenciales del calendario estaban ocupadas cuando hice la comprobación.",
    renewal: "El acceso necesitaba renovarse cuando hice la comprobación.",
    reconnect: "El acceso necesitaba volver a conectarse cuando hice la comprobación.",
    messages: "mensajes sin leer al momento de la comprobación",
    threads: "conversaciones sin leer al momento de la comprobación",
    open: "Comprobaciones pendientes o sin verificar",
    uncertain: "Es posible que una acción haya comenzado. Su resultado sigue sin confirmarse.",
    integrations: "Abrir Integraciones",
  },
};

function describeRow(row: PartialReportRow, copy: typeof words.en, number: Intl.NumberFormat) {
  if (row.status === "configured") {
    const provider = row.provider === "google" ? "Google" : row.provider === "mcp" ? "MCP" : row.provider;
    return <><strong>{provider}</strong> · {number.format(row.count)} {copy.configured}</>;
  }
  if (row.status === "empty") return copy.empty;
  if (row.status === "withheld") return copy.withheld;
  if (row.status === "denied") return copy.denied;
  const source = row.source === "calendar" ? copy.calendar : row.source === "gmail" ? copy.gmail : undefined;
  const detail = row.status === "failed" && row.reason === "credential_busy" ? copy.busy
    : row.status === "failed" && row.reason === "renewal_required" ? copy.renewal
    : row.status === "failed" && row.reason === "reconnect_required" ? copy.reconnect
    : row.status === "confirmed" && row.count !== undefined
      ? number.format(row.count) + " " + (row.unit === "threads" ? copy.threads : copy.messages)
    : copy[row.status];
  return source ? <><strong>{source}</strong> · {detail}</> : detail;
}

/** Present only the source-checked history attached to this Desktop request. */
export function ConversationPartialReport({ report, locale, onOpenIntegrations }: {
  report: PartialReport; locale?: string; onOpenIntegrations?: () => void;
}) {
  const desktopLocale = locale ?? (typeof navigator === "undefined" ? "en" : navigator.language);
  const language = desktopLocale?.split("-")[0].toLowerCase() === "es" ? "es" : "en";
  const copy = words[language];
  const number = new Intl.NumberFormat(language);
  const reason = report.interruption === "model_unavailable" || report.interruption === "model_timeout" ? copy.model
    : report.interruption === "time_limit" ? copy.time : copy.interrupted;
  return <article className="message assistant conversation-message conversation-failure-recovery conversation-partial-report" aria-label={copy.heading} lang={language}>
    <div className="conversation-failure-speaker" aria-hidden="true">Alphonse</div>
    <div className="message-markdown" dir="auto">
      <p><strong>{copy.heading}</strong></p>
      <p>{reason}</p>
      {report.rows.length > 0 && <ul>{report.rows.map((row, index) => <li key={index}>{describeRow(row, copy, number)}</li>)}</ul>}
      {report.open_checks > 0 && <p>{copy.open} · {number.format(report.open_checks)}</p>}
      {report.unresolved_action && <p>{copy.uncertain}</p>}
    </div>
    {report.next_action === "open_integrations" && onOpenIntegrations
      && <div className="conversation-failure-actions"><button type="button" onClick={onOpenIntegrations}>{copy.integrations}</button></div>}
  </article>;
}
