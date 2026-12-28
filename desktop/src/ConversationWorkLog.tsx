import { useEffect, useRef, useState, type ReactNode } from "react";
import { type OwnerRequest } from "./ownerConversation";
import { ConversationEvidence, WITHHELD_OUTCOME, conversationEvidence } from "./ConversationEvidence";

type WorkEvent = { label: string; outcome: string; gmail_label?: string; schedule_change?: unknown };
type WorkLog = {
  status: string; failure_code: string | null; notice: string; events: WorkEvent[];
  model_parse_stages?: string[];
  recovery_refusals?: unknown;
  gmail_review?: unknown;
  action_recovery?: "check_device_state";
  activity?: { recorded_action_count: number; unconfirmed_effect_count: number; pending_tool: boolean; progress?: "source_pending" | "unchanged"; pending_intent?: string | null; outcome_counts?: { tool_kind: string; outcome: string; count: number }[]; latest?: { tool_kind: string; outcome: string; effects: string; detail?: string | null; gmail_label?: string } | null };
};
type GmailReview = { lookbackDays: number; start: Date; end: Date; pagesChecked: number; messagesChecked: number };

const TOOL_LABELS: Record<string, string> = {
  conversation_search: "Conversation history search", conversation_source: "Conversation source",
  web_search: "Web search", web_source: "Web source", local_command: "Local command",
  clock: "Clock check", schedules: "Schedule check", mail: "Unread mail check", mail_search: "Gmail search",
  calendar: "Google Calendar check", gmail: "Gmail check", outlook: "Outlook / Hotmail check", approved_integration: "Approved integration check",
  skills: "Skill catalog check", named_skill: "Named skill check", other: "Tool",
};
const OUTCOME_LABELS: Record<string, string> = {
  recorded: "an observation was recorded", source_pending: "the source reported a pending result", no_results: "no results were returned", source_failed: "could not be completed",
  not_dispatched: "did not run", effect_unconfirmed: "the effect is unconfirmed", source_withheld: "earlier evidence is unavailable", source_incomplete: "returned incomplete information",
  partial: "returned partial results because some search engines failed",
  timed_out: "timed out", interrupted: "was interrupted", exit_zero: "ended; what it achieved is unknown", exit_nonzero: "ended with a nonzero status; what that means for this request is unknown", unknown: "outcome is unknown",
};
const MCP_CONNECTION_LABELS: Record<"en" | "es", Record<string, string>> = {
  en: {
    recorded: "The MCP server responded and returned its tool list.",
    source_failed: "The MCP connection check could not be completed.",
    not_dispatched: "The MCP connection check did not run.",
    source_withheld: "The MCP connection result is no longer available.",
  },
  es: {
    recorded: "El servidor MCP respondió y devolvió su lista de herramientas.",
    source_failed: "No se pudo comprobar la conexión MCP.",
    not_dispatched: "La comprobación de la conexión MCP no se ejecutó.",
    source_withheld: "El resultado de la comprobación de la conexión MCP ya no está disponible.",
  },
};
const EMPTY_LOG_LABELS = {
  en: { running: "No tool observations recorded yet.", settled: "No tool observations were recorded for this request." },
  es: { running: "Aún no se han registrado observaciones de herramientas.", settled: "No se registraron observaciones de herramientas para esta solicitud." },
} as const;
const PROGRESS_LABELS = {
  en: { check_device_state: "Check the device’s current state before deciding whether to repeat the action.", source_pending: "A source reported a pending result.", unchanged: "The latest check added no new evidence.", unconfirmed_effects: "The log cannot confirm the effects of some recorded actions." },
  es: { check_device_state: "Revisa el estado actual del dispositivo antes de decidir si repites la acción.", source_pending: "Una fuente informó que el resultado sigue pendiente.", unchanged: "La última comprobación no aportó evidencia nueva.", unconfirmed_effects: "El registro no confirma el efecto de algunas acciones." },
} as const;
const COMMAND_OUTCOMES: Record<string, string> = {
  exit_zero: "reported a normal command exit", exit_nonzero: "returned a code that can indicate a problem",
  timed_out: "timed out", interrupted: "were interrupted", unknown: "had an unknown outcome",
};
const INTENT_LABELS: Record<string, string> = {
  find_information: "find information", check_state: "check a state", make_change: "make a change", other: "use a tool",
};
const DETAIL_LABELS: Record<string, string> = {
  timeout: "The request timed out", http_error: "An HTTP error was reported", invalid_response: "The response could not be read",
  upstream_search_failed: "Upstream search engines failed",
  unresolvable_host: "The source address could not be resolved", output_too_large: "The response was too large",
};
const PARSE_STAGE_LABELS: Record<string, string> = {
  outer_object: "The response could not be read as a JSON object",
  arguments_not_string: "Tool arguments had the wrong format",
  arguments_invalid_json: "Tool arguments could not be decoded as JSON",
  arguments_not_object: "Tool arguments did not decode to an object",
};


const RECOVERY_LABELS = {
  en: {
    heading: "Steps that could not proceed",
    owner_clock: "The change needed a current clock check.",
    owner_schedules: "The change needed a current schedule check.",
    owner_schedule_time: "The proposed schedule needed a valid future time.",
    owner_schedule_reply_time_unresolved: "The timing reply needed a specific date and time.",
    owner_schedule_clarification_already_used: "This question already led to a schedule.",
    decision_format_invalid: "Alphonse could not read one of its proposed steps.",
    answer_not_verified: "Alphonse held back an answer it could not verify.",
    parse_repair_effect_withheld: "Alphonse held back a change while checking how to recover.",
    duplicate_proposal_withheld: "Alphonse held back a repeated proposal.",
  },
  es: {
    heading: "Pasos que no pudieron continuar",
    owner_clock: "El cambio requería comprobar la hora actual.",
    owner_schedules: "El cambio requería revisar la programación vigente.",
    owner_schedule_time: "La programación propuesta requería una hora futura válida.",
    owner_schedule_reply_time_unresolved: "La respuesta requería una fecha y una hora concretas.",
    owner_schedule_clarification_already_used: "Esta pregunta ya dio lugar a una tarea programada.",
    decision_format_invalid: "Alphonse no pudo leer uno de los pasos propuestos.",
    answer_not_verified: "Alphonse retuvo una respuesta que no pudo verificar.",
    parse_repair_effect_withheld: "Alphonse retuvo un cambio mientras comprobaba cómo continuar.",
    duplicate_proposal_withheld: "Alphonse retuvo una propuesta repetida.",
  },
} as const;
type RecoveryRefusal = Exclude<keyof typeof RECOVERY_LABELS.en, "heading">;
function validRecoveryRefusal(value: unknown): value is RecoveryRefusal {
  return typeof value === "string" && value !== "heading" && Object.hasOwn(RECOVERY_LABELS.en, value);
}

function validGmailLabel(value: unknown): value is string {
  return typeof value === "string" && value.length > 0 && value === value.trim() && Array.from(value).length <= 256;
}

function boundedInteger(value: unknown, minimum: number, maximum = Number.MAX_SAFE_INTEGER): value is number {
  return typeof value === "number" && Number.isSafeInteger(value) && value >= minimum && value <= maximum;
}

function utcInstant(value: unknown): Date | undefined {
  if (typeof value !== "string" || !/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?(?:Z|\+00:00)$/.test(value)) return;
  const instant = new Date(value);
  if (Number.isFinite(instant.getTime()) && instant.toISOString().slice(0, 19) === value.slice(0, 19)) return instant;
}

// A receipt records what this request saved. Only show fields verified by the
// owner endpoint, never a proposed tool argument or a model's description.
function scheduleReceipt(event: WorkEvent, language: "en" | "es"): string | undefined {
  if (event.label !== "Schedule change" || !event.schedule_change || typeof event.schedule_change !== "object") return;
  const { action, run_at, timezone, completed_on, execution_may_have_started, status } =
    event.schedule_change as Record<string, unknown>;
  const es = language === "es";
  const locale = es ? "es-MX" : "en-US";
  const dateOptions = { year: "numeric", month: "short", day: "numeric" } as const;
  if (action === "cancelled" && typeof execution_may_have_started === "boolean") {
    return (es ? "Se canceló la tarea." : "Task cancelled.") + (execution_may_have_started
      ? es ? " Es posible que ya hubiera empezado." : " A run may already have started." : "");
  }
  if ((action === "logged" || action === "already_logged") && typeof completed_on === "string") {
    const day = utcInstant(completed_on + "T00:00:00Z");
    if (!day) return;
    const date = day.toLocaleDateString(locale, { ...dateOptions, timeZone: "UTC" });
    return action === "logged"
      ? (es ? `Se registró la actividad del ${date}.` : `Logged completion for ${date}.`)
      : (es ? `La actividad del ${date} ya estaba registrada.` : `Completion for ${date} was already logged.`);
  }
  const start = utcInstant(run_at);
  if ((action !== "daily" && action !== "once") || !start || typeof timezone !== "string"
      || timezone.length > 64 || !/^[A-Za-z0-9_+/-]+$/.test(timezone)) return;
  try {
    const date = start.toLocaleDateString(locale, { ...dateOptions, timeZone: timezone });
    const time = start.toLocaleTimeString(locale, { hour: "numeric", minute: "2-digit",
      second: start.getUTCSeconds() ? "2-digit" : undefined, timeZone: timezone });
    const when = es ? `${date} a las ${time} (${timezone})` : `${date} at ${time} (${timezone})`;
    const saved = action === "daily"
      ? (es ? `Se programó una tarea diaria desde el ${when}.` : `Saved a daily task starting ${when}.`)
      : (es ? `Se programó una tarea única para el ${when}.` : `Saved a one-time task for ${when}.`);
    return saved + (status === "cancelled" ? (es ? " Después se canceló." : " Later cancelled.")
      : status === "paused" ? (es ? " Está en pausa." : " Now paused.")
      : status === "failed" ? (es ? " Falló la ejecución." : " The run failed.") : "");
  } catch {
    return;
  }
}

function gmailReview(value: unknown): GmailReview | undefined {
  if (!value || typeof value !== "object") return;
  const { lookback_days, start_at, end_at, pages_checked, messages_reviewed } = value as Record<string, unknown>;
  const start = utcInstant(start_at);
  const end = utcInstant(end_at);
  if (!start || !end || start >= end || !boundedInteger(lookback_days, 1, 365)
      || !boundedInteger(pages_checked, 0) || !boundedInteger(messages_reviewed, 0)) return;
  return { lookbackDays: lookback_days, start, end, pagesChecked: pages_checked, messagesChecked: messages_reviewed };
}

function gmailReviewDates(review: GmailReview, timezone: string): string {
  const date = { month: "short", day: "numeric", year: "numeric" } as const;
  let formatter;
  try {
    formatter = new Intl.DateTimeFormat(undefined, { ...date, timeZone: timezone });
  } catch {
    formatter = new Intl.DateTimeFormat(undefined, { ...date, timeZone: "UTC" });
  }
  if (typeof formatter.formatRange === "function") return formatter.formatRange(review.start, review.end);
  return `${formatter.format(review.start)} – ${formatter.format(review.end)}`;
}

export function focusRequestWorkLog(messageId: string): boolean {
  const details = document.getElementById(`conversation-work-log-${messageId}`);
  if (!(details instanceof HTMLDetailsElement)) return false;
  details.open = true;
  const summary = details.querySelector<HTMLElement>("summary");
  summary?.focus();
  return document.activeElement === summary;
}

/** Render only bounded descriptions and counts returned by the owner-scoped endpoint. */
export function ConversationWorkLog({ request, messageId, historyRevision = 0, active, timezone = "UTC", revealFailure = false, summary = "Work log", showEvidenceLimits = false, labelContextId, disclosureId, actionRecovery, children }: { request: OwnerRequest; messageId: string; historyRevision?: number; active: boolean; timezone?: string; revealFailure?: boolean; summary?: string; showEvidenceLimits?: boolean; labelContextId?: string; disclosureId?: string; actionRecovery?: "check_device_state"; children?: ReactNode }) {
  const [open, setOpen] = useState(active || revealFailure);
  const wasVisible = useRef({ active, revealFailure });
  useEffect(() => {
    if ((active && !wasVisible.current.active) || (revealFailure && !wasVisible.current.revealFailure)) setOpen(true);
    wasVisible.current = { active, revealFailure };
  }, [active, revealFailure]);
  const [response, setResponse] = useState<{ request: OwnerRequest; messageId: string; historyRevision: number; log: WorkLog | null } | null>(null);
  const lastResponseForTurn = response?.messageId === messageId && response.request === request ? response : null;
  const currentResponse = lastResponseForTurn?.historyRevision === historyRevision ? lastResponseForTurn : null;
  // Keep the disclosure node and keyboard focus while dropping obsolete contents.
  const detailsLog = (currentResponse ?? lastResponseForTurn)?.log;
  const hasDetails = Boolean(detailsLog?.events.length || detailsLog?.model_parse_stages?.length);
  const log = currentResponse?.log;
  const unavailable = currentResponse !== null && log === null;
  useEffect(() => {
    if (!open && !active) return;
    let cancelled = false;
    let issued = 0;
    let applied = 0;
    const load = async () => {
      const sequence = ++issued;
      try {
        const result = await request<WorkLog>("experimental_owner_work_log", { message_id: messageId });
        if (!result || !Array.isArray(result.events) || result.events.length > 101
            || !result.events.every((event) => typeof event.label === "string" && event.label.length <= 100
              && typeof event.outcome === "string" && event.outcome.length <= 100
              && (event.gmail_label === undefined || validGmailLabel(event.gmail_label)))
            || typeof result.notice !== "string" || result.notice.length > 200
            || (result.action_recovery !== undefined && result.action_recovery !== "check_device_state")
            || !["running", "blocked", "completed", "waiting_user", "cancelled", "interrupted"].includes(result.status)
            || (result.failure_code !== null && typeof result.failure_code !== "string")
            || (result.model_parse_stages !== undefined && (!Array.isArray(result.model_parse_stages)
              || result.model_parse_stages.length > 4 || !result.model_parse_stages.every((stage) =>
                typeof stage === "string" && Object.hasOwn(PARSE_STAGE_LABELS, stage))))
            || (result.activity !== undefined && (!result.activity ||
              !Number.isSafeInteger(result.activity.recorded_action_count) || result.activity.recorded_action_count < 0 ||
              !Number.isSafeInteger(result.activity.unconfirmed_effect_count) || result.activity.unconfirmed_effect_count < 0 ||
              typeof result.activity.pending_tool !== "boolean" ||
              (result.activity.outcome_counts !== undefined && (!Array.isArray(result.activity.outcome_counts) ||
                result.activity.outcome_counts.length > 100 || !result.activity.outcome_counts.every((item) => item &&
                  typeof item.tool_kind === "string" && item.tool_kind.length <= 40 && typeof item.outcome === "string" && item.outcome.length <= 40 &&
                  Number.isSafeInteger(item.count) && item.count > 0 && item.count <= 100) ||
                result.activity.outcome_counts.reduce((total, item) => total + item.count, 0) > 100))))) throw new Error("invalid");
        if (!cancelled && sequence > applied) { applied = sequence; setResponse({ request, messageId, historyRevision, log: result }); }
      } catch { if (!cancelled && sequence > applied) { applied = sequence; setResponse({ request, messageId, historyRevision, log: null }); } }
    };
    void load();
    const timer = active ? window.setInterval(() => void load(), 2000) : undefined;
    return () => { cancelled = true; if (timer) window.clearInterval(timer); };
  }, [request, messageId, historyRevision, active, open, revealFailure]);

  const language = typeof navigator !== "undefined" && navigator.language?.split("-")[0].toLowerCase() === "es" ? "es" : "en";
  const groups: { event: WorkEvent; count: number }[] = [];
  for (const recorded of log?.events ?? []) {
    const event: WorkEvent = recorded.outcome === WITHHELD_OUTCOME
      ? { label: language === "es" ? "Evidencia anterior" : "Earlier evidence", outcome: recorded.outcome }
      : recorded;
    // Preserve order and do not merge observations separated by a different event.
    const last = groups[groups.length - 1];
    if (last && !event.schedule_change && last.event.label === event.label && last.event.outcome === event.outcome
        && last.event.gmail_label === event.gmail_label) last.count++;
    else groups.push({ event, count: 1 });
  }
  const count = log?.activity?.recorded_action_count;
  const latest = log?.activity?.latest;
  const latestLabel = latest && latest.outcome !== "source_withheld" && Object.hasOwn(TOOL_LABELS, latest.tool_kind) ? TOOL_LABELS[latest.tool_kind] : undefined;
  const latestGmailLabel = latest?.tool_kind === "mail_search" && latest.outcome !== "source_withheld" && validGmailLabel(latest.gmail_label) ? latest.gmail_label : undefined;
  const latestOutcome = latest && Object.hasOwn(OUTCOME_LABELS, latest.outcome) ? OUTCOME_LABELS[latest.outcome] : undefined;
  const gmailLabels = (log?.events ?? []).flatMap(({ gmail_label, outcome }) => gmail_label && outcome !== WITHHELD_OUTCOME ? [gmail_label] : []);
  const gmailSearchOrder = gmailLabels.length > 1 ? gmailLabels.join(" → ") : null;
  const latestIncludedInSearchOrder = gmailSearchOrder && latestGmailLabel && latest?.outcome === "recorded";
  const commands = (log?.activity?.outcome_counts ?? []).filter((item) => item.tool_kind === "local_command");
  const commandSummary = commands.filter((item) => Object.hasOwn(COMMAND_OUTCOMES, item.outcome))
    .map((item) => `${item.count} ${item.outcome === "interrupted" && item.count === 1 ? "was interrupted" : COMMAND_OUTCOMES[item.outcome]}`).join("; ");
  const intent = active && log?.status === "running" && log.activity?.pending_tool && log.activity.pending_intent;
  const intentLabel = intent && Object.hasOwn(INTENT_LABELS, intent) ? INTENT_LABELS[intent] : undefined;
  const latestDetail = latest?.detail && Object.hasOwn(DETAIL_LABELS, latest.detail) ? DETAIL_LABELS[latest.detail] : undefined;
  const parseStages = log?.model_parse_stages ?? [];
  const review = active && log?.status === "running" ? gmailReview(log.gmail_review) : undefined;
  const progress = active && log?.status === "running" ? log.activity?.progress : undefined;
  const evidence = conversationEvidence(log, language);
  const mcpLabels = MCP_CONNECTION_LABELS[language];
  const latestMcpOutcome = latest?.tool_kind === "mcp_connection" && Object.hasOwn(mcpLabels, latest.outcome)
    ? mcpLabels[latest.outcome] : latest?.tool_kind === "mcp_tool" && latest.outcome === "not_dispatched"
      ? (language === "es" ? "La herramienta MCP no se ejecutó." : "The MCP tool did not run.") : undefined;
  const refusals = Array.isArray(log?.recovery_refusals)
    ? [...new Set(log.recovery_refusals.filter(validRecoveryRefusal))] : [];
  const recoveryCopy = RECOVERY_LABELS[language];
  const progressLabel = progress === "source_pending" || progress === "unchanged"
    ? PROGRESS_LABELS[language][progress] : undefined;
  const checkDeviceState = actionRecovery === "check_device_state" || active && log?.action_recovery === "check_device_state";
  return <>{checkDeviceState && <p className="conversation-work-log" role="note" lang={language}>{PROGRESS_LABELS[language].check_device_state}</p>}
  {progressLabel && <p className="conversation-work-log" role="status" lang={language}>{progressLabel}</p>}
  {review && <div className="conversation-gmail-progress" role="status">
    <strong>Gmail review · Past {review.lookbackDays} {review.lookbackDays === 1 ? "day" : "days"}</strong>
    <span>{gmailReviewDates(review, timezone)}</span>
    <span>{review.pagesChecked} {review.pagesChecked === 1 ? "page" : "pages"} checked · {review.messagesChecked} {review.messagesChecked === 1 ? "message" : "messages"} checked so far</span>
  </div>}
  <details id={disclosureId} className="conversation-work-log" open={open} onToggle={(event) => setOpen(event.currentTarget.open)}>
    <summary id={labelContextId ? `work-log-summary-${messageId}` : undefined} aria-labelledby={labelContextId ? `work-log-summary-${messageId} ${labelContextId}` : undefined}>
      {summary}
      {evidence.summary && <span className="conversation-evidence-summary" lang={language}>{evidence.summary}</span>}
    </summary>
    {children}
    {showEvidenceLimits && <p>These are recorded observations, not source content or proof of an action’s effects.</p>}
    <ConversationEvidence rows={evidence.rows} language={language} />
    {unavailable ? <p>Work log is unavailable or not recorded for this request.</p> : !log ? <p>Checking recorded work…</p> : <>
      {count ? <p>{count} tool {count === 1 ? "observation" : "observations"} recorded.</p>
        : count === undefined && log.events.length > 0 ? <p>Recorded work is available in technical details.</p>
        : !review && <p lang={language}>{EMPTY_LOG_LABELS[language][active && log.status === "running" ? "running" : "settled"]}</p>}
      {refusals.length > 0 && <section lang={language} aria-label={recoveryCopy.heading}>
        <p>{recoveryCopy.heading}</p>
        <ul>{refusals.map(reason => <li key={reason}>{recoveryCopy[reason]}</li>)}</ul>
      </section>}
      {commandSummary && <p>Local commands: {commandSummary}. Some commands use these codes for other reasons. They do not establish what happened with your request.</p>}
      {groups.map(({ event }, index) => {
        const receipt = scheduleReceipt(event, language);
        return receipt && <p key={index} lang={language}>{receipt}</p>;
      })}
      {gmailSearchOrder && <p>Gmail search · {gmailSearchOrder}</p>}
      {latestMcpOutcome && <p lang={language}>{latestMcpOutcome}</p>}
      {latestLabel && latestOutcome && !latestIncludedInSearchOrder && progress !== "source_pending" && !(latest?.tool_kind === "local_command" && commandSummary) && <p>{latestLabel}{latestGmailLabel && ` · ${latestGmailLabel}`}: {latestOutcome}.{latestDetail && ` ${latestDetail}.`}</p>}
      {!review && Boolean(log.activity?.pending_tool) && <p>{intentLabel && `Alphonse says it plans to ${intentLabel}. `}A tool request was recorded; whether it ran is unconfirmed.</p>}
      {Boolean(log.activity?.unconfirmed_effect_count) && <p>{PROGRESS_LABELS[language].unconfirmed_effects}</p>}
    </>}
    {hasDetails && <details className="conversation-work-log-details">
      <summary>Technical details</summary>
      {groups.length > 0 && <ol>{groups.map(({ event, count: groupCount }, index) => <li key={index}>{event.label}{event.gmail_label && ` · ${event.gmail_label}`} · {event.outcome}{groupCount > 1 && ` (${groupCount} times)`}</li>)}</ol>}
      {parseStages.length > 0 && <ul>{parseStages.map((stage) => <li key={stage}>{PARSE_STAGE_LABELS[stage]}</li>)}</ul>}
    </details>}
    {log && <small>{log.notice}</small>}
  </details></>;
}
