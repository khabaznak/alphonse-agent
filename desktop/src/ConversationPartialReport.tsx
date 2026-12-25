import type { PartialReport, PartialReportRow } from "./conversationFailures";
import { ownerActionLimitCopy, ownerEffortLimitCopy, ownerGmailReviewDispositionCopy } from "./ownerConversation";

const words = {
  en: {
    heading: "What I could verify",
    stopped: "Request stopped",
    noFindings: "I don’t have any verified findings for this request.",
    webExcerpt: "From a recorded Web page",
    webIncomplete: "Only part of the page was captured.",
    tokenUnverified: "The remaining requested checks and any conclusions that depend on them are still unverified.",
    tokenNext: "If you have the remaining source material, you can share it in a new message.",
    interrupted: "I couldn’t finish this request.",
    answerUnverified: "I held back my answer because I couldn’t verify it.",
    questionUnverified: "I couldn’t verify my follow-up question, so I held it back.",
    homeBlocked: "I blocked the Home Assistant lookup because I couldn’t confirm the outcome of an earlier action.",
    integrationBlocked: "I blocked this integration request because I couldn’t confirm the outcome of an earlier action.",
    homeNext: "If the device appears in Home Assistant, send me its name or status. Otherwise, send me the name or IP address shown on the device.",
    integrationNext: "Check the earlier action in the connected app before repeating it.",
    local: (n: string) => n === "1" ? "I ran one local command." : `I ran ${n} local commands.`,
    nonzero: (n: string) => `${n} reported a possible error.`,
    timedOut: (n: string) => `${n} timed out.`,
    cancelled: (n: string) => `${n} ${n === "1" ? "was" : "were"} interrupted.`,
    localUnverified: "I couldn’t confirm what the commands achieved.",
    singleUnverified: "I couldn’t confirm what the command achieved.",
    model: "I couldn’t get a model response to finish this request.",
    conversationSourceChanged: "A Conversation source changed or became unavailable before I could verify the requested detail.",
    conversationRecallStopped: "I couldn’t recover the detail you asked for",
    conversationInputLimit: "I reached the context limit before I could finish checking the conversation.",
    conversationSearchLocated: "I found matches in earlier messages.",
    conversationMessageUnreviewed: "I retrieved an earlier message, but its text wasn’t available for review.",
    conversationMessagePartial: "I retrieved earlier message text, and only part of it was available for review.",
    conversationMessageClipped: "I could retrieve only part of an earlier message.",
    conversationDetails: "Search details",
    conversationUnverified: "I can’t confirm the part of the answer that depends on the unchecked material.",
    conversationNext: "If you have the relevant passage or another source you can share, include it in a new message.",
    time: "This request reached its time limit before I could finish.",
    sourceChanged: "A source changed or access was revoked before I could finish this request.",
    gmail: "Gmail", calendar: "Google Calendar", outlook: "Outlook / Hotmail",
    mcp: "Approved integration", conversation: "Conversation",
    sourceUnavailable: "The earlier result is unavailable.",
    configuredOne: "enabled connection in settings",
    configured: "enabled connections in settings",
    empty: "I found no enabled integrations in settings.",
    withheld: "Some earlier evidence is unavailable.",
    inventoryChanged: "Some settings have changed since I checked which integrations were enabled.",
    denied: "A check was blocked before it ran.",
    pending: "The check was pending when work stopped.",
    incomplete: "The check returned limited results.",
    searchCoverage: (checked: string, total: string) =>
      `The search returned the first ${checked} of ${total} matches. The remaining matches may contain relevant information.`,
    messageCoverage: (checked: string, total: string) =>
      `I retrieved the first ${checked} of ${total} characters of an earlier message. The remaining text could change the answer.`,
    noMessageChecked: (total: string) => "No part of the " + total + "-character message could be checked.",
    modelCoverage: (total: string, ranges: string) =>
      `I retrieved a past message of ${total} characters. The model input omitted characters ${ranges}. Those passages could change the answer.`,
    failed: "The check couldn’t be verified.",
    confirmed: "The read completed.",
    unconfirmed: "An action may have run. Check its effect before retrying.",
    busy: "Calendar credentials were busy when I checked.",
    renewal: "Access needed renewal when I checked.",
    reconnect: "Access needed to be reconnected when I checked.",
    messages: "unread messages at the time of the check",
    threads: "unread threads at the time of the check",
    open: "Checks still open or unverified",
    openOther: "Other checks still open or unverified",
    openNamed: "Still to verify",
    endpoint: "Endpoint check for",
    unattempted: "I didn’t run this check.",
    criterion: { inventory: "Coverage of enabled integrations", gmail: "Gmail Inbox check",
      calendar: "Google Calendar events for the requested time window" },
    uncertain: "An action may have started. Its outcome is unconfirmed.",
    integrations: "Open integration settings",
    integrationNote: "You can review the connection in Settings → Integrations.",
    gmailSettings: "Open Gmail settings",
    gmailNote: "Review Gmail access or reconnect the account in Settings → Integrations → Gmail.",
    gmailAccessNote: "Review which Gmail access is enabled in Settings.",
  },
  es: {
    heading: "Lo que pude verificar",
    stopped: "Solicitud interrumpida",
    noFindings: "No tengo ningún hallazgo verificado para esta solicitud.",
    webExcerpt: "De una página web consultada",
    webIncomplete: "Solo se guardó una parte de la página.",
    tokenUnverified: "Las comprobaciones pendientes y las conclusiones que dependen de ellas siguen sin verificarse.",
    tokenNext: "Si tienes las fuentes que faltan, puedes compartirlas en un mensaje nuevo.",
    interrupted: "No pude terminar esta solicitud.",
    answerUnverified: "No pude verificar mi respuesta, así que no la envié.",
    questionUnverified: "No pude verificar mi pregunta de seguimiento, así que no la envié.",
    homeBlocked: "Bloqueé la consulta a Home Assistant porque no pude confirmar el resultado de una acción anterior.",
    integrationBlocked: "Bloqueé la solicitud a la integración porque no pude confirmar el resultado de una acción anterior.",
    homeNext: "Si el dispositivo aparece en Home Assistant, envíame su nombre o estado. Si no aparece, envíame el nombre o la dirección IP que muestra el dispositivo.",
    integrationNext: "Comprueba el resultado de la acción anterior en la aplicación conectada antes de repetirla.",
    local: (n: string) => n === "1" ? "Ejecuté un comando local." : `Ejecuté ${n} comandos locales.`,
    nonzero: (n: string) => `${n} ${n === "1" ? "indicó" : "indicaron"} un posible error.`,
    timedOut: (n: string) => `Se agotó el tiempo de espera de ${n}.`,
    cancelled: (n: string) => `Se ${n === "1" ? "interrumpió" : "interrumpieron"} ${n}.`,
    localUnverified: "No pude confirmar el resultado de los comandos.",
    singleUnverified: "No pude confirmar el resultado del comando.",
    model: "No pude obtener una respuesta del modelo para terminar la solicitud.",
    conversationSourceChanged: "Una fuente de Conversación cambió o dejó de estar disponible antes de que pudiera verificar el dato que pediste.",
    conversationRecallStopped: "No pude recuperar el dato que pediste",
    conversationInputLimit: "Alcancé el límite de contexto antes de terminar de revisar la conversación.",
    conversationSearchLocated: "Encontré coincidencias en mensajes anteriores.",
    conversationMessageUnreviewed: "Recuperé un mensaje anterior, pero su texto quedó fuera de la revisión.",
    conversationMessagePartial: "Recuperé texto de mensajes anteriores y solo una parte estuvo disponible para revisar.",
    conversationMessageClipped: "Solo pude recuperar parte de un mensaje anterior.",
    conversationDetails: "Detalles de la búsqueda",
    conversationUnverified: "No puedo confirmar la parte de la respuesta que depende del contenido sin revisar.",
    conversationNext: "Si tienes el fragmento pertinente u otra fuente que puedas compartir, añade esa información a un mensaje nuevo.",
    time: "La solicitud alcanzó su límite de tiempo antes de que pudiera terminarla.",
    sourceChanged: "Una fuente cambió o se revocó el acceso antes de que pudiera terminar la solicitud.",
    gmail: "Gmail", calendar: "Calendario de Google", outlook: "Outlook / Hotmail",
    mcp: "Integración autorizada", conversation: "Conversación",
    sourceUnavailable: "El resultado anterior no está disponible.",
    configuredOne: "conexión habilitada en Ajustes",
    configured: "conexiones habilitadas en Ajustes",
    empty: "No encontré integraciones habilitadas en Ajustes.",
    withheld: "Parte de la evidencia anterior ya no está disponible.",
    inventoryChanged: "Parte de la configuración cambió desde que revisé qué integraciones estaban habilitadas.",
    denied: "Una comprobación se bloqueó antes de ejecutarse.",
    pending: "La comprobación seguía pendiente cuando se interrumpió el trabajo.",
    incomplete: "La comprobación devolvió resultados limitados.",
    searchCoverage: (checked: string, total: string) =>
      `La búsqueda devolvió las primeras ${checked} de ${total} coincidencias. Las demás podrían contener información relevante.`,
    messageCoverage: (checked: string, total: string) =>
      `Recuperé los primeros ${checked} de ${total} caracteres de un mensaje anterior. El resto podría cambiar la respuesta.`,
    noMessageChecked: (total: string) => "No pude revisar ninguna parte del mensaje de " + total + " caracteres.",
    modelCoverage: (total: string, ranges: string) =>
      `Recuperé un mensaje anterior de ${total} caracteres. Quedaron fuera del contexto del modelo los caracteres ${ranges}. Esos pasajes podrían cambiar la respuesta.`,
    failed: "No pude verificar el resultado de la comprobación.",
    confirmed: "La lectura se completó.",
    unconfirmed: "Es posible que una acción se haya ejecutado. Verifica su efecto antes de volver a intentarla.",
    busy: "Las credenciales del calendario estaban ocupadas cuando hice la comprobación.",
    renewal: "El acceso necesitaba renovarse cuando hice la comprobación.",
    reconnect: "El acceso necesitaba volver a conectarse cuando hice la comprobación.",
    messages: "mensajes sin leer al momento de la comprobación",
    threads: "conversaciones sin leer al momento de la comprobación",
    open: "Comprobaciones pendientes o sin verificar",
    openOther: "Otras comprobaciones pendientes o sin verificar",
    openNamed: "Falta verificar",
    endpoint: "Comprobación del endpoint en",
    unattempted: "No hice esta comprobación.",
    criterion: { inventory: "Cobertura de las integraciones habilitadas", gmail: "Comprobación de la bandeja de entrada de Gmail",
      calendar: "Eventos de Google Calendar para el período solicitado" },
    uncertain: "Es posible que una acción haya comenzado. Su resultado sigue sin confirmarse.",
    integrations: "Abrir ajustes de Integraciones",
    integrationNote: "Puedes revisar la conexión en Ajustes → Integraciones.",
    gmailSettings: "Abrir ajustes de Gmail",
    gmailNote: "Revisa el acceso a Gmail o vuelve a conectar la cuenta en Ajustes → Integraciones → Gmail.",
    gmailAccessNote: "Revisa en Ajustes qué acceso a Gmail está habilitado.",
  },
};

function describeRow(row: PartialReportRow, copy: typeof words.en, number: Intl.NumberFormat) {
  if (row.source === "local") {
    return [
      copy.local(number.format(row.count)),
      row.nonzero && copy.nonzero(number.format(row.nonzero)),
      row.timed_out && copy.timedOut(number.format(row.timed_out)),
      row.interrupted && copy.cancelled(number.format(row.interrupted)),
      row.count === 1 ? copy.singleUnverified : copy.localUnverified,
    ].filter(Boolean).join(" ");
  }
  if (row.source === "mcp" && row.status === "denied") {
    return row.lookup === "home_assistant" ? copy.homeBlocked : copy.integrationBlocked;
  }
  if (row.source === "web") {
    return <><span>{copy.webExcerpt} · <strong>{row.hostname}</strong></span>{" "}
      <q dir="auto">{row.excerpt}</q>{row.status === "incomplete" && <> {copy.webIncomplete}</>}</>;
  }
  if (row.status === "withheld") {
    if (row.source === "inventory") return copy.inventoryChanged;
    if (row.source === "evidence") return copy.withheld;
    return <><strong>{copy[row.source]}</strong> · {copy.sourceUnavailable}</>;
  }
  if (row.source === "conversation") {
    if (row.scope === "message_context") {
      if (row.checked === 0) return copy.noMessageChecked(number.format(row.total));
      const ranges = row.omitted_ranges.map(([start, end]) =>
        start + 1 === end ? number.format(end) : `${number.format(start + 1)}–${number.format(end)}`);
      return copy.modelCoverage(number.format(row.total), ranges.join(", "));
    }
    const coverage = row.scope === "search_matches" ? copy.searchCoverage : copy.messageCoverage;
    return coverage(number.format(row.checked), number.format(row.total));
  }
  if (row.status === "configured") {
    const provider = row.provider === "google" ? "Google" : row.provider === "mcp" ? "MCP" : row.provider;
    return <><strong>{provider}</strong> · {number.format(row.count)} {row.count === 1 ? copy.configuredOne : copy.configured}</>;
  }
  if (row.status === "empty") return copy.empty;
  const source = row.source === "evidence" || row.source === "inventory" ? undefined : copy[row.source];
  const detail = row.status === "failed" && row.reason === "credential_busy" ? copy.busy
    : row.status === "failed" && row.reason === "renewal_required" ? copy.renewal
    : row.status === "failed" && row.reason === "reconnect_required" ? copy.reconnect
    : row.status === "confirmed" && row.count !== undefined
      ? number.format(row.count) + " " + (row.unit === "threads" ? copy.threads : copy.messages)
    : copy[row.status];
  return source ? <><strong>{source}</strong> · {detail}</> : detail;
}

function coverageRows(report: PartialReport) {
  return report.rows.filter(row => row.source === "conversation" && row.status === "incomplete");
}

function reportLanguage(report: PartialReport, locale?: string) {
  const desktopLocale = locale ?? report.language ?? (typeof navigator === "undefined" ? "en" : navigator.language);
  return desktopLocale?.split("-")[0].toLowerCase() === "es" ? "es" : "en";
}

/** Use the same history-validated coverage in the work log and the partial answer. */
export function ConversationRecallCoverage({ report }: { report: PartialReport }) {
  if (report.interruption !== "input_reservation_limit") return null;
  const rows = coverageRows(report);
  if (!rows.length) return null;
  const language = reportLanguage(report);
  const copy = words[language];
  const number = new Intl.NumberFormat(language);
  return <section lang={language} aria-label={copy.conversationDetails}>
    <p>{copy.conversationDetails}</p>
    <ul>{rows.map((row, index) => <li key={index}>{describeRow(row, copy, number)}</li>)}</ul>
  </section>;
}

/** Present only the source-checked history attached to this Desktop request. */
export function ConversationPartialReport({ report, locale, onOpenIntegrations, onOpenGmail, recoveryButtonId }: {
  report: PartialReport; locale?: string; onOpenIntegrations?: () => void; onOpenGmail?: () => void;
  recoveryButtonId?: string;
}) {
  const language = reportLanguage(report, locale);
  const copy = words[language];
  const number = new Intl.NumberFormat(language);
  const list = new Intl.ListFormat(language);
  const otherChecks = report.open_checks - report.open_criteria.length;
  const gmailDisposition = ownerGmailReviewDispositionCopy(report.interruption, language);
  const gmailAction = report.next_action === "open_gmail_settings" && onOpenGmail;
  const openSettings = gmailAction || (!gmailDisposition && report.next_action && onOpenIntegrations);
  const actionLimit = report.interruption === "action_limit" ? ownerActionLimitCopy(language) : undefined;
  const conversationRows = coverageRows(report);
  const conversationGap = report.rows.some(row => row.source === "conversation");
  const conversationInputStop = conversationRows.length > 0 && report.interruption === "input_reservation_limit";
  const hasMatches = conversationRows.some(row => row.scope === "search_matches" && row.checked > 0);
  const hasUnreadMessage = conversationRows.some(row => row.scope === "message_context" && row.checked === 0);
  const hasPartialMessage = conversationRows.some(row => row.scope === "message_context" && row.checked > 0);
  const hasClippedMessage = conversationRows.some(row => row.scope === "message" && row.checked > 0);
  const homeBlocked = report.rows.some(row => row.source === "mcp" && row.status === "denied" && row.lookup === "home_assistant");
  const integrationBlocked = report.rows.some(row => row.source === "mcp" && row.status === "denied");
  const shownRows = conversationInputStop
    ? report.rows.filter(row => row.source !== "conversation" || row.status !== "incomplete") : report.rows;
  const reason = gmailDisposition?.message ?? (conversationGap && report.interruption === "source_changed" ? copy.conversationSourceChanged
    : conversationInputStop ? copy.conversationInputLimit
    : report.interruption === "answer_unverified" ? copy.answerUnverified
    : report.interruption === "clarification_unverified" ? copy.questionUnverified
    : report.interruption === "model_unavailable" || report.interruption === "model_timeout" ? copy.model
    : report.interruption === "time_limit" ? copy.time
    : report.interruption === "source_changed" ? copy.sourceChanged
    : actionLimit?.reached ?? ownerEffortLimitCopy(report.interruption, language)?.message ?? copy.interrupted);
  const heading = conversationInputStop ? copy.conversationRecallStopped
    : report.scope_unverified && !report.rows.length ? copy.stopped : copy.heading;
  return <article className="message assistant conversation-message conversation-failure-recovery conversation-partial-report" aria-label={heading} lang={language}>
    <div className="conversation-failure-speaker" aria-hidden="true">Alphonse</div>
    <div className="message-markdown" dir="auto">
      <p><strong>{heading}</strong></p>
      <p>{reason}</p>
      {gmailDisposition ? <p>{gmailDisposition.remaining}</p>
        : report.scope_unverified && !report.rows.length && <p>{copy.noFindings}</p>}
      {conversationInputStop && <>
        {hasMatches && <p>{copy.conversationSearchLocated}</p>}
        {hasUnreadMessage && <p>{copy.conversationMessageUnreviewed}</p>}
        {hasPartialMessage && <p>{copy.conversationMessagePartial}</p>}
        {hasClippedMessage && <p>{copy.conversationMessageClipped}</p>}
      </>}
      {shownRows.length > 0 && <ul>{shownRows.map((row, index) => <li key={index}>{describeRow(row, copy, number)}</li>)}</ul>}
      {report.open_criteria.length > 0 && <>
        <p><strong>{copy.openNamed}</strong></p>
        <ul>{report.open_criteria.map(item => "hostname" in item
          ? <li key={item.hostname}>{copy.endpoint} <strong>{item.hostname}</strong> · {copy.unattempted}</li>
          : <li key={item.sources.join(",")}>{list.format(item.sources.map(source => copy.criterion[source]))}</li>)}</ul>
      </>}
      {otherChecks > 0 && <p>{report.open_criteria.length ? copy.openOther : copy.open} · {number.format(otherChecks)}</p>}
      {conversationGap && !conversationInputStop && <>
        <p>{copy.conversationUnverified}</p>
        <p>{copy.conversationNext}</p>
      </>}
      {report.scope_unverified && report.rows.length > 0 && <p>{copy.tokenUnverified}</p>}
      {report.scope_unverified && report.rows.some(row => row.source === "web")
        && report.interruption !== "model_provider_quota" && <p>{copy.tokenNext}</p>}
      {report.unresolved_action && <p>{copy.uncertain}</p>}
      {integrationBlocked && <p>{homeBlocked ? copy.homeNext : copy.integrationNext}</p>}
      {actionLimit && report.open_checks > 0 && <p>{actionLimit.continueChecks}</p>}
    </div>
    {openSettings && <>
      <p>{gmailDisposition ? copy.gmailAccessNote : gmailAction ? copy.gmailNote : copy.integrationNote}</p>
      <div className="conversation-failure-actions"><button id={recoveryButtonId} type="button" onClick={openSettings}>
        {gmailAction ? copy.gmailSettings : copy.integrations}
      </button></div>
    </>}
  </article>;
}
