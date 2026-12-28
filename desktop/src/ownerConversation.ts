/** Opt-in owner-conversation transport; the daemon remains the authority. */
import type { Attachment } from "./ConversationMedia";
import type { CommittedEffect, McpSetupDraft, OutlookInboxOutcome, OutlookInboxResult, OutlookInboxStatus, OutlookIndependentFindings } from "./types";
import { decodePrivateProviderSurface, type A2uiSurface } from "./a2ui";
import { decodeFailureRecovery, decodePartialReport, decodeScheduleNotice, isGmailReviewDisposition, type FailureRecovery, type PartialReport, type ScheduleNotice } from "./conversationFailures";
import { decodeMcpSetupDraft } from "./mcpSetupDraft";
import { decodeOwnerDeferral, sameOwnerDeferral, type OwnerDeferral } from "./ownerRecovery";
import { decodePrivateCardCompanion } from "./conversationHistory";
export type OwnerRequest = <T>(method: string, params?: Record<string, unknown>) => Promise<T>;

type Pending = {
  messageId: string;
  pickupStarted: boolean;
  paused?: boolean;
  background?: boolean;
  foregroundYielded?: boolean;
  foregroundWaiting?: boolean;
  deferral?: OwnerDeferral;
  acknowledgementToken?: string;
  acknowledgementInFlight?: boolean;
  acknowledgementRetryAttempted?: boolean;
  privateDraftPending?: boolean;
};
type Status = "pending" | "deferred" | "abandoned" | "continuation_paused" | "continuation_accepted" | "continuation_declined" | "ready" | "started_unconfirmed" | "client_acknowledged" | "failed" | "unavailable";
export type OwnerCapability = { owner_only?: boolean; processing_ready?: boolean; continuation_available?: boolean; blocking_reason?: string | null; paused_legacy_requests?: number };
type StatusReply = OwnerCapability & { status?: Status; failure_code?: string; failure_recovery?: unknown; schedule_failure?: unknown; schedule_reply_to?: unknown; background_readback?: unknown; foreground_yielded?: unknown; foreground_waiting?: unknown; resume_at?: unknown; condition?: unknown };
type Pickup = { reply_language?: unknown; message_id: string; message: string; acknowledgement_token: string; delivery_status: string; kind?: "answer" | "question"; committed_effect?: CommittedEffect; private_calendar?: true; private_gmail?: true; private_gmail_count?: true; private_history_read?: true; status_question?: true; private_a2ui?: unknown; private_card_companion?: unknown; outlook_inbox_status?: OutlookInboxStatus; outlook_inbox_result?: unknown; mcp_setup_draft?: unknown; private_mcp_read?: true; action_recovery?: unknown };
export function separateConversationCopy() {
  const language = typeof navigator !== "undefined" && navigator.language?.split("-")[0].toLowerCase() === "es"
    ? "es" : "en";
  return language === "es" ? {
    language, ask: "Preguntar por separado usando el historial",
    queue: "Enviar después de la solicitud en espera", steer: "Actualizar la solicitud en espera",
    waiting: "Esperando una respuesta de la fuente.", stop: "Detener esta solicitud",
    scopeUnavailable: "La consulta separada solo puede usar el historial y el reloj. Envía la solicitud en la conversación principal para usar otras herramientas.",
    stopping: "Solicitando la detención…", stopped: "Se solicitó detener esta solicitud.",
    finished: "Esta solicitud ya no está activa.", stopUnconfirmed: "No se pudo confirmar la detención.",
  } : {
    language, ask: "Ask separately using chat history",
    queue: "Send after the waiting request", steer: "Update the waiting request",
    waiting: "Waiting for the source to respond.", stop: "Stop this request",
    scopeUnavailable: "A separate chat can only use conversation history and the clock. Send the request in the main conversation to use other tools.",
    stopping: "Requesting a stop…", stopped: "Stop requested.",
    finished: "This request is no longer active.", stopUnconfirmed: "The stop could not be confirmed.",
  };
}
export function ownerActionLimitCopy(locale?: string) {
  const language = locale ? (locale.split("-")[0].toLowerCase() === "es" ? "es" : "en") : separateConversationCopy().language;
  return language === "es" ? {
    language, label: "Límite de herramientas", field: "Máximo de llamadas a herramientas",
    hint: "Solo para esta solicitud. Deja el campo vacío para no fijar un límite. Alphonse aún puede verificar el resultado de un cambio que ya intentó hacer.",
    invalid: "Escribe un número entero no negativo dentro del rango permitido.",
    newRequest: "El límite de herramientas solo se puede aplicar a una solicitud nueva.",
    unavailable: "No se pudo aplicar el límite de herramientas. Tu borrador se conserva.",
    reached: "Alcancé el límite de herramientas antes de terminar.",
    continueChecks: "Para continuar, envía una nueva solicitud solo para las comprobaciones pendientes y elige un límite que las cubra.",
  } : {
    language, label: "Tool call limit", field: "Maximum tool calls",
    hint: "For this request only. Leave blank to set no limit. Alphonse may still check the outcome of a change it already attempted.",
    invalid: "Enter a whole number of zero or more within the supported range.",
    newRequest: "A tool call limit can only be set for a new request.",
    unavailable: "The tool call limit could not be applied. Your draft is preserved.",
    reached: "I reached the tool call limit before finishing.",
    continueChecks: "To continue, send a new request for just the remaining checks and choose a limit that covers them.",
  };
}

export function ownerGmailReviewDispositionCopy(code?: string, locale?: string) {
  if (!code || !isGmailReviewDisposition(code)) return;
  const language = locale ? (locale.split("-")[0].toLowerCase() === "es" ? "es" : "en") : separateConversationCopy().language;
  const message = language === "es" ? {
    gmail_review_access_changed: "El acceso a Gmail cambió antes de que pudiera terminar la revisión.",
    gmail_review_stopped: "Detuve la revisión de Gmail como pediste.",
    gmail_review_interrupted: "La lectura de Gmail se interrumpió antes de que pudiera verificar el resultado.",
  } : {
    gmail_review_access_changed: "Gmail access changed before I could finish the review.",
    gmail_review_stopped: "I stopped the Gmail review as requested.",
    gmail_review_interrupted: "The Gmail read was interrupted before I could verify its result.",
  };
  return {
    message: message[code],
    remaining: language === "es" ? "Los resultados restantes de Gmail siguen sin verificarse."
      : "The remaining Gmail results are unverified.",
  };
}

export function ownerEffortLimitCopy(code?: string, locale?: string) {
  const language = locale ? (locale.split("-")[0].toLowerCase() === "es" ? "es" : "en") : separateConversationCopy().language;
  const messages: Record<string, string> = language === "es" ? {
    model_provider_quota: "El proveedor del modelo informó que se alcanzó su cuota de uso.",
    input_budget_limit: "La siguiente consulta superaba el presupuesto de entrada configurado para esta solicitud.",
    output_budget_limit: "La siguiente respuesta superaba el presupuesto de salida configurado para esta solicitud.",
  } : {
    model_provider_quota: "The model provider reported that its usage quota was reached.",
    input_budget_limit: "The next model call would exceed the input budget configured for this request.",
    output_budget_limit: "The next model call would exceed the output budget configured for this request.",
  };
  return code && Object.prototype.hasOwnProperty.call(messages, code) ? { language, message: messages[code] } : undefined;
}

export function parseOwnerActionLimit(input: string): number | undefined | null {
  const text = input.trim();
  if (!text) return undefined;
  const value = Number(text);
  return /^[0-9]+$/.test(text) && Number.isSafeInteger(value) ? value : null;
}

type OwnerIngressReply = { message_id: string; accepted_at?: string };
type OwnerAnswer = (
  messageId: string, answer: string, kind: "answer" | "question", effect?: CommittedEffect,
  privateReply?: "calendar" | "gmail" | "outlook" | "mcp", privateSurface?: A2uiSurface,
  outlookInbox?: OutlookInboxOutcome, mcpDraft?: McpSetupDraft, actionRecovery?: "check_device_state", privateCardCompanion?: string, replyLanguage?: string,
) => void;
const OUTLOOK_INBOX_STATUSES: ReadonlySet<OutlookInboxStatus> = new Set([
  "complete", "inbox_access_required", "account_ambiguous", "paused", "refresh_required",
  "reconnect_required", "provider_denied", "provider_busy", "read_unavailable",
]);

function decodeOutlookIndependentFindings(value: unknown): OutlookIndependentFindings | undefined {
  if (!value || typeof value !== "object" || Array.isArray(value)) return undefined;
  const source = value as Record<string, unknown>;
  if (!Object.keys(source).length || Object.keys(source).some((key) => key !== "gmail" && key !== "settings")) return undefined;
  const findings: OutlookIndependentFindings = {};
  if ("gmail" in source) {
    const gmail = source.gmail as Record<string, unknown> | undefined;
    if (gmail?.status === "complete" && typeof gmail.count === "number" && Number.isSafeInteger(gmail.count)
        && gmail.count >= 0 && (gmail.unit === "messages" || gmail.unit === "threads")
        && typeof gmail.observed_at === "string" && gmail.observed_at.length <= 40
        && /^\d{4}-\d{2}-\d{2}T.*(?:Z|[+-]\d{2}:\d{2})$/.test(gmail.observed_at)
        && Number.isFinite(Date.parse(gmail.observed_at))) {
      findings.gmail = { status: gmail.status, count: gmail.count, unit: gmail.unit, observed_at: gmail.observed_at };
    } else if (gmail?.status === "unavailable") {
      findings.gmail = { status: gmail.status };
    } else return undefined;
  }
  if ("settings" in source) {
    const settings = source.settings as Record<string, unknown> | undefined;
    if (settings?.status === "complete" && Array.isArray(settings.integrations) && settings.integrations.length <= 4096) {
      const integrations: { provider: string; count: number }[] = [];
      const providers = new Set<string>();
      for (const item of settings.integrations) {
        if (!item || typeof item.provider !== "string" || !/^[a-z][a-z0-9_-]{0,63}$/.test(item.provider)
            || typeof item.count !== "number" || !Number.isSafeInteger(item.count) || item.count < 1
            || providers.has(item.provider)) return undefined;
        providers.add(item.provider);
        integrations.push({ provider: item.provider, count: item.count });
      }
      findings.settings = { status: settings.status, integrations };
    } else if (settings?.status === "unavailable") {
      findings.settings = { status: settings.status };
    } else return undefined;
  }
  return findings;
}

function decodeOutlookInboxResult(value: unknown): OutlookInboxResult | undefined {
  if (!value || typeof value !== "object" || Array.isArray(value)) return undefined;
  const { count, observed_at, timezone, locale, independent_findings, question } = value as Record<string, unknown>;
  if (typeof count !== "number" || !Number.isSafeInteger(count) || count < 0
      || typeof observed_at !== "string" || observed_at.length > 40
      || !/^\d{4}-\d{2}-\d{2}T.*(?:Z|[+-]\d{2}:\d{2})$/.test(observed_at) || !Number.isFinite(Date.parse(observed_at))
      || typeof timezone !== "string" || !timezone || timezone.length > 64) return undefined;
  try {
    new Intl.DateTimeFormat(undefined, { timeZone: timezone });
  } catch {
    return undefined;
  }
  let canonicalLocale: string | undefined;
  if (typeof locale === "string" && locale.length <= 64) {
    try { [canonicalLocale] = Intl.getCanonicalLocales(locale); } catch { /* Use the Desktop locale. */ }
  }
  const findings = independent_findings === undefined ? undefined : decodeOutlookIndependentFindings(independent_findings);
  if (independent_findings !== undefined && !findings) return undefined;
  if (question !== undefined && (typeof question !== "string" || !question.trim() || Array.from(question).length > 360)) return undefined;
  return { count, observed_at, timezone, ...(canonicalLocale ? { locale: canonicalLocale } : {}),
    ...(findings ? { independent_findings: findings } : {}), ...(question ? { question } : {}) };
}

/** Prefer the daemon's durable ingress instant; older daemons may omit it. */
export function ownerAcceptedAt(value: unknown, fallback: string): string {
  if (typeof value === "string" && /(?:Z|[+-]\d{2}:\d{2})$/i.test(value) && Number.isFinite(Date.parse(value))) return value;
  return fallback;
}

/** Old notifications remain untouched until their intended recipient and delivery are reconciled. */
export function legacyNotificationReviewMessage(value: unknown): string {
  if (value === null) return "Earlier notifications could not be checked for review.";
  if (!value || typeof value !== "object") return "";
  const summary = value as Record<string, unknown>;
  const counts = [summary.owner_scoped, summary.ambiguous, summary.unassigned];
  if (!counts.every((n) => typeof n === "number" && Number.isSafeInteger(n) && n >= 0)) return "";
  const total = (counts as number[]).reduce((a, b) => a + b, 0);
  if (!total) return "";
  return `${total} earlier ${total === 1 ? "notification needs" : "notifications need"} review. They have not been resent automatically.`;
}

/** The exclusive owner worker cannot process the legacy queue. */
export function ownerUnavailableMessage(reason?: string | null): string {
  if (reason === "legacy_claim_conflict") return "Earlier queued work or its saved state needs review before the simpler loop can start; your message was not sent.";
  if (reason === "queue_unavailable") return "The conversation queue is unavailable. Your message was not sent.";
  return "Owner conversation is not ready; your message was not sent.";
}

/** Fixed, non-sensitive categories supplied by the daemon; never render raw errors. */
export function ownerFailureMessage(code?: string): string {
  if (code === "separate_scope_unavailable") return separateConversationCopy().scopeUnavailable;
  const messages: Record<string, string> = {
    cancel_requested: "Cancellation was requested.",
    time_limit: "The request reached its time limit before completion.",
    media_unavailable: separateConversationCopy().language === "es"
      ? "Alphonse no pudo leer los archivos adjuntos. Revisa el historial antes de volver a intentarlo con un modelo compatible, un archivo más claro o un mensaje de texto."
      : "Alphonse couldn’t read the attachments. Check the conversation history before trying again with a compatible model, a clearer file or a text message.",
    model_unavailable: "The model step failed; its specific cause was not recorded.",
    model_not_configured: "No model is configured for this request. Check inference settings.",
    model_cli_missing: "The configured model command could not be found. Check the Codex CLI installation and inference settings.",
    model_auth_unverified: "The model provider's sign-in could not be verified. Check the Codex CLI sign-in and inference settings.",
    model_auth_required: "The model provider requires sign-in. Check the Codex CLI sign-in and inference settings.",
    model_cli_upgrade_required: "The model command needs an update. Check the Codex CLI and inference settings.",
    model_timeout: "The model provider did not finish within its time limit.",
    model_empty_response: "The model returned an empty response.",
    model_response_invalid: "The model response could not be read in the required format.",
    input_reservation_limit: "The request context exceeded the reserved model input limit.",
    output_reservation_limit: "The model response exceeded the reserved output limit.",
    usage_unconfirmed: "Model usage could not be verified.",
    usage_limit_exceeded: "The model exceeded the request's usage limit.",
    model_call_limit: "The next model call could not be reserved within this request's limit.",
    source_unavailable: "A needed source was unavailable or access was denied.",
    source_changed: "A source changed or access was revoked during the request.",
    action_unconfirmed: "An action may have happened. Check the relevant device or service before trying again.",
    source_incomplete: "A source could not be verified as complete.",
    unsupported_operation: "This request needs an operation that is not available in owner conversation mode.",
    prerequisite_unavailable: separateConversationCopy().language === "es"
      ? "Faltaba una comprobación necesaria. Consulta el registro para ver qué se pudo verificar."
      : "A required check was still missing. Review the Work Log to see what could be verified.",
    action_limit: ownerActionLimitCopy().reached,
    answer_unverified: "Alphonse could not verify its proposed answer. The specific reason was not recorded.",
    clarification_unverified: "The follow-up question could not be checked, so it was not sent.",
    clarification_review_unavailable: "The clarification check is unavailable, so the follow-up question was not sent.",
  };
  const reason = ownerEffortLimitCopy(code) ?? ownerGmailReviewDispositionCopy(code);
  if (reason) return reason.message;
  return code && Object.prototype.hasOwnProperty.call(messages, code)
    ? messages[code] : "The request could not be completed; its result may be unavailable or unconfirmed.";
}

export class FailedReferenceUnavailableError extends Error {
  constructor() {
    super("That failed request is no longer available to reference. Remove the reference or select it again; your draft was not sent.");
    this.name = "FailedReferenceUnavailableError";
  }
}

export class OwnerQuestionUnavailableError extends Error {
  constructor() {
    const spanish = typeof navigator !== "undefined" && navigator.language?.split("-")[0].toLowerCase() === "es";
    super(spanish
      ? "Ya no puedes responder a esta pregunta. Quita la referencia y añade la solicitud completa a tu borrador antes de enviarlo."
      : "You can no longer reply to this question. Remove the reference and add the full request to your draft before sending.");
    this.name = "OwnerQuestionUnavailableError";
  }
}

export class PendingQuestionUnavailableError extends Error {
  constructor() {
    const spanish = typeof navigator !== "undefined" && navigator.language?.split("-")[0].toLowerCase() === "es";
    super(spanish
      ? "La pregunta cambió o ya no espera respuesta. Tu borrador se conservó."
      : "That question changed or is no longer waiting for a reply. Your draft was kept.");
    this.name = "PendingQuestionUnavailableError";
  }
}

/** A confirmed failed request can be displayed beside its own message. */
export class OwnerRequestFailed extends Error {
  constructor(readonly messageId: string, readonly failureCode?: string, readonly recovery?: FailureRecovery,
    readonly partialReport?: PartialReport, readonly scheduleNotice?: ScheduleNotice) {
    super(ownerFailureMessage(failureCode));
    this.name = "OwnerRequestFailed";
  }
}

/**
 * In-memory tracking is intentional: a lost pickup or submission response is
 * uncertain and must not be repeated automatically.
 */
/** Ignore a pending snapshot from a previous member's conversation instance. */
export function ownerBusyFor(snapshot: { conversation: OwnerConversation | null; busy: boolean }, current: OwnerConversation | null): boolean {
  return current !== null && snapshot.conversation === current && snapshot.busy;
}

type OwnerPollEvents = {
  canPickUp?: () => boolean;
  onPrivateHistory?: () => void;
  onDeferral?: (messageId: string, work: OwnerDeferral | undefined, changed: boolean) => void;
  onAcknowledged?: () => void;
};

export class OwnerConversation {
  private pending = new Map<string, Pending>();
  private submitting = false;
  private submissionUncertain = false;
  constructor(private readonly request: OwnerRequest) {}

  /** Background work stays in the polling set without blocking an independent request. */
  hasPending(): boolean { return this.blockingState() !== "idle"; }
  // A lost status transition can delay a background or deferred answer too.
  // Uncertain pickups and exhausted retries require explicit recovery.
  needsStatusCheck(): boolean {
    return [...this.pending.values()].some(item => !item.pickupStarted ||
      (!!item.acknowledgementToken && !item.acknowledgementRetryAttempted && !item.acknowledgementInFlight));
  }
  /** Identify work the user can address through the active composer. */
  isWorking(): boolean { return this.submitting || this.activeMessageId() !== undefined; }
  hasUncertainSubmission(): boolean { return this.submissionUncertain; }
  activeMessageId(): string | undefined {
    if (this.submissionUncertain || this.submitting) return undefined;
    return [...this.pending.values()].find((item) => !item.pickupStarted && !item.paused && !item.background)?.messageId;
  }

  waitingMessageId(): string | undefined {
    return [...this.pending.values()].find((pending) => pending.foregroundWaiting)?.messageId;
  }

  canSendSeparateRequest(messageId?: string): boolean {
    return messageId !== undefined && this.pending.size === 1 && this.activeMessageId() === messageId
      && this.pending.get(messageId)?.foregroundYielded === true;
  }

  /** Restore only a still-waiting message identified by the authenticated Desktop session. */
  async adoptWaiting(messageId: string): Promise<void> {
    if (!/^[0-9a-f]{32}$/.test(messageId) || this.hasPending() || this.pending.has(messageId)) return;
    const status = await this.request<StatusReply>("experimental_owner_status", { message_id: messageId });
    if (status.status !== "pending" || status.foreground_waiting !== true
        || this.hasPending() || this.pending.has(messageId)) return;
    this.pending.set(messageId, { messageId, pickupStarted: false, foregroundWaiting: true,
      foregroundYielded: status.foreground_yielded === true });
  }

  async queueFollowup(prompt: string, activeMessageId: string, requestId: string): Promise<"queued" | "late"> {
    const result = await this.request<{ id?: string; status?: string }>("experimental_owner_followup_add", {
      active_message_id: activeMessageId, prompt, request_id: requestId,
    });
    if (result?.id !== requestId || (result.status !== "queued" && result.status !== "late")) throw new Error("Follow-up submission could not be confirmed.");
    return result.status;
  }

  /** Adopt only a server-confirmed ready released item; never repick an uncertain delivery. */
  async adoptReleased(messageId: string): Promise<boolean> {
    if (this.hasPending()) return false;
    const status = await this.request<StatusReply>("experimental_owner_status", { message_id: messageId });
    if (status.status !== "ready" || this.hasPending()) return false;
    this.adoptReady(messageId);
    return true;
  }


  /** Distinguish active work from a one-shot delivery requiring recovery. */
  blockingState(): "idle" | "working" | "acknowledgement" | "uncertain" {
    if (this.submissionUncertain) return "uncertain";
    const tracked = [...this.pending.values()];
    if (this.submitting || tracked.some((item) => !item.pickupStarted && !item.background)) return "working";
    if (tracked.some((item) => item.pickupStarted && !item.acknowledgementToken)) return "uncertain";
    return tracked.some((item) => item.pickupStarted) ? "acknowledgement" : "idle";
  }

  /** Remove a locally tracked request only after the server confirms a stop. */
  forgetAbandoned(messageId: string): void { this.pending.delete(messageId); }

  /** Explicitly resume a listed ready answer after the Desktop app reloads. */
  adoptReady(messageId: string): void {
    const hasBlockingRequest = [...this.pending.values()].some((item) => !item.background || item.pickupStarted);
    if (!/^[0-9a-f]{32}$/.test(messageId) || this.submitting
        || (hasBlockingRequest && !this.pending.has(messageId))) {
      throw new Error("Resolve the current request before opening another answer.");
    }
    const current = this.pending.get(messageId);
    if (current?.pickupStarted) throw new Error("This answer is already unconfirmed and cannot be fetched again automatically.");
    if (!current) this.pending.set(messageId, { messageId, pickupStarted: false });
  }

  async send(
    prompt: string, replyToMessageId?: string, failedRequestMessageId?: string, separateFromMessageId?: string,
    maxToolActions?: number, pendingQuestion?: { message: string; revision?: string }, attachments?: Attachment[],
  ): Promise<OwnerIngressReply> {
    if (attachments?.length && (replyToMessageId || failedRequestMessageId || separateFromMessageId || pendingQuestion)) {
      throw new Error("Send attachments in a new message.");
    }
    const blocked = this.blockingState();
    if (separateFromMessageId !== undefined) {
      if (replyToMessageId || failedRequestMessageId || !this.canSendSeparateRequest(separateFromMessageId)) {
        throw new Error("The active request can no longer run alongside a separate request. Your draft is preserved.");
      }
    } else if (blocked === "working") {
      throw new Error("Wait for the current conversation to finish.");
    }
    if (blocked === "acknowledgement") throw new Error("Desktop received the answer. To finish saving it to conversation history, choose Retry saving answer.");
    if (blocked === "uncertain") throw new Error("The previous message or answer could not be confirmed. Check the request in Conversation before trying again.");
    if ((pendingQuestion && !replyToMessageId)
        || (replyToMessageId !== undefined && !/^[0-9a-f]{32}$/.test(replyToMessageId))) {
      throw new Error("This question could not be selected for a reply.");
    }
    if (failedRequestMessageId !== undefined && (!/^[0-9a-f]{32}$/.test(failedRequestMessageId) || replyToMessageId !== undefined)) {
      throw new Error("This failed request could not be selected for a reply.");
    }
    if (maxToolActions !== undefined && (!Number.isSafeInteger(maxToolActions) || maxToolActions < 0)) {
      throw new Error(ownerActionLimitCopy().invalid);
    }
    this.submitting = true;
    let queued: OwnerIngressReply;
    try {
      const capability = await this.request<StatusReply>("experimental_owner_status", {});
      if (capability.processing_ready !== true) throw new Error(ownerUnavailableMessage(capability.blocking_reason));
      try {
        queued = await this.request("experimental_owner_ingress", {
          prompt, ...(attachments?.length ? { attachments } : {}),
          ...(replyToMessageId === undefined ? {} : { reply_to_message_id: replyToMessageId }),
          ...(failedRequestMessageId === undefined ? {} : { failed_request_message_id: failedRequestMessageId }),
          ...(separateFromMessageId === undefined ? {} : { separate_conversation: true }),
          ...(maxToolActions === undefined ? {} : { max_tool_actions: maxToolActions }),
          ...(pendingQuestion ? { require_pending_question: true, pending_question_text: pendingQuestion.message,
            ...(pendingQuestion.revision ? { pending_question_revision: pendingQuestion.revision } : {}) } : {}),
        });
      } catch (cause) {
        // This exact daemon rejection is issued before enqueue; transport failures remain uncertain.
        if (attachments?.length && cause instanceof Error) {
          if (["ValueError: owner_media_unsupported", "ValueError: owner_media_invalid", "ValueError: owner_media_too_large"].includes(cause.message)) {
            throw new Error("Couldn’t attach these files. Check the file types and sizes, then try again. Your draft was kept.");
          }
          if (["ValueError: owner_media_unavailable", "ValueError: owner_ingress_payload_denied"].includes(cause.message)) {
            throw new Error("Attachments are unavailable. Your draft was kept. Remove the files to send just the text.");
          }
        }
        if (failedRequestMessageId && cause instanceof Error && cause.message === "ValueError: owner_failure_reference_unavailable") {
          throw new FailedReferenceUnavailableError();
        }
        if (pendingQuestion && cause instanceof Error) {
          if (cause.message === "ValueError: owner_question_context_unavailable") throw new PendingQuestionUnavailableError();
          if (cause.message === "ValueError: owner_ingress_payload_denied") {
            throw new Error("This daemon cannot verify the current question. Your draft was kept.");
          }
        }
        if (replyToMessageId && cause instanceof Error && cause.message === "ValueError: owner_question_context_unavailable") {
          throw new OwnerQuestionUnavailableError();
        }
        if (maxToolActions !== undefined && cause instanceof Error
            && ["ValueError: owner_action_limit_invalid", "ValueError: owner_ingress_payload_denied"].includes(cause.message)) {
          throw new Error(ownerActionLimitCopy().unavailable);
        }
        this.submissionUncertain = true;
        throw new Error("Message submission could not be confirmed. Check the conversation before sending it again.");
      }
      if (!queued || typeof queued.message_id !== "string" || !/^[0-9a-f]{32}$/.test(queued.message_id)) {
        this.submissionUncertain = true;
        throw new Error("Message submission could not be confirmed. Check the conversation before sending it again.");
      }
      this.pending.set(queued.message_id, { messageId: queued.message_id, pickupStarted: false });
      return queued;
    } finally {
      this.submitting = false;
    }
  }

  async poll(onAnswer: OwnerAnswer, events?: OwnerPollEvents): Promise<boolean> {
    let acknowledgementRecovered = false;
    let failure: { cause: unknown } | undefined;
    for (const pending of [...this.pending.values()]) {
      try {
        acknowledgementRecovered = await this.pollRequest(pending, onAnswer, events) || acknowledgementRecovered;
      } catch (cause) {
        // Keep polling independent work while the affected request retains its original delivery guards.
        failure ??= { cause };
      }
    }
    if (failure) throw failure.cause;
    return acknowledgementRecovered;
  }

  private async pollRequest(pending: Pending, onAnswer: OwnerAnswer, events?: OwnerPollEvents): Promise<boolean> {
    if (!this.pending.has(pending.messageId)) return false;
    if (pending.pickupStarted) {
      // Only the exact-token acknowledgement is retryable. Never ask for
      // the draft again, even after an unknown socket outcome.
      if (!pending.acknowledgementToken || pending.acknowledgementInFlight) return false;
      const state = await this.request<StatusReply>("experimental_owner_status", { message_id: pending.messageId });
      if (!this.pending.has(pending.messageId) || pending.acknowledgementInFlight) return false;
      this.stopForWithheldSources(pending, state);
      if (state.status === "client_acknowledged") {
        this.pending.delete(pending.messageId);
        events?.onAcknowledged?.();
        return true;
      }
      // A daemon restart loses its in-memory status cache even when the
      // original acknowledgment committed. The server's exact-token
      // acknowledgment endpoint verifies the durable owner, checkpoint,
      // history and token before returning success, so the same bounded
      // retry is safe when status is unavailable too. This never repeats
      // the one-shot pickup or proves that a person read the answer.
      if (state.status !== "started_unconfirmed" && state.status !== "unavailable") {
        throw this.unconfirmedAcknowledgement(pending);
      }
      if (pending.acknowledgementRetryAttempted) {
        throw this.unconfirmedAcknowledgement(pending);
      }
      // A bounded same-token retry cannot start another pickup. Repeated
      // failures need explicit recovery rather than an endless retry loop.
      pending.acknowledgementRetryAttempted = true;
      await this.acknowledge(pending, events?.onAcknowledged);
      return true;
    }
    const state = await this.request<StatusReply>("experimental_owner_status", { message_id: pending.messageId });
    // Poll cycles can overlap; another cycle may have started the pickup
    // while this status call was in flight.
    if (!this.pending.has(pending.messageId) || pending.pickupStarted) return false;
    pending.foregroundYielded = state.status === "pending" && state.foreground_yielded === true;
    pending.foregroundWaiting = state.status === "pending" && state.foreground_waiting === true;
    if (state.status === "deferred") {
      const confirmed = decodeOwnerDeferral(state);
      if (!confirmed) throw new Error("The deferred request could not be confirmed.");
      const changed = !sameOwnerDeferral(pending.deferral, confirmed);
      pending.deferral = confirmed;
      pending.background = true;
      events?.onDeferral?.(pending.messageId, confirmed, changed);
      return false;
    }
    if (pending.deferral) {
      pending.deferral = undefined;
      events?.onDeferral?.(pending.messageId, undefined, true);
    }
    if (state.status === "pending" || state.status === "continuation_accepted" || state.status === "continuation_paused") {
      if (state.status === "pending" && state.background_readback === true) pending.background = true;
      pending.paused = state.status === "continuation_paused";
      return false;
    }
    if (state.status === "continuation_declined" || state.status === "abandoned") { this.pending.delete(pending.messageId); return false; }
    if (state.status !== "ready") {
      if (state.status === "failed") this.pending.delete(pending.messageId);
      pending.pickupStarted = true;
      if (state.status === "failed") throw new OwnerRequestFailed(pending.messageId, state.failure_code,
        decodeFailureRecovery(state.failure_recovery), decodePartialReport(state.failure_recovery),
        decodeScheduleNotice(state.failure_code, state.schedule_failure, state.schedule_reply_to));
      throw new Error(state.status === "started_unconfirmed"
        ? "The answer could not be confirmed. It will not be fetched again automatically."
        : "This conversation needs attention; its result may be unavailable or unconfirmed.");
    }
    // A status read can span a blur, authority change or reconnect.
    // Leave a ready answer untouched until the live audience resumes.
    if (events?.canPickUp && !events.canPickUp()) return false;
    // Mark locally before making the one-shot call, including if the network
    // fails after the server has durably started the response.
    pending.pickupStarted = true;
    let pickup: Pickup & StatusReply;
    try {
      pickup = await this.request("experimental_owner_take_draft", { message_id: pending.messageId });
    } catch {
      throw new Error("The answer could not be confirmed. It will not be fetched again automatically.");
    }
    this.stopForWithheldSources(pending, pickup);
    const statusQuestion = pickup?.kind === "question" && pickup.status_question === true;
    const outlookStatus = pickup?.outlook_inbox_status;
    const mcpDraft = decodeMcpSetupDraft(pickup?.mcp_setup_draft);
    const hasMcp = pickup?.mcp_setup_draft !== undefined || pickup?.private_mcp_read !== undefined;
    const outlookResult = decodeOutlookInboxResult(pickup?.outlook_inbox_result);
    const outlookInbox: OutlookInboxOutcome | undefined = outlookStatus === "complete"
      ? outlookResult && { status: outlookStatus, result: outlookResult }
      : outlookStatus && { status: outlookStatus };
    if (!pickup || pickup.message_id !== pending.messageId || typeof pickup.message !== "string"
        || typeof pickup.acknowledgement_token !== "string" || pickup.delivery_status !== "started_unconfirmed"
        || (pickup.kind !== undefined && pickup.kind !== "answer" && pickup.kind !== "question")
        || (pickup.private_calendar !== undefined && (pickup.private_calendar !== true || pickup.kind !== "answer"))
        || (pickup.private_gmail !== undefined && (pickup.private_gmail !== true || pickup.kind !== "answer"))
        || (pickup.status_question !== undefined && !statusQuestion)
        || (pickup.private_gmail_count !== undefined && (pickup.private_gmail_count !== true || (pickup.kind !== "answer" && !statusQuestion)))
        || (pickup.private_history_read !== undefined && pickup.private_history_read !== true)
        || (hasMcp && (pickup.kind !== "answer" || pickup.private_calendar !== undefined
          || pickup.private_gmail !== undefined || outlookStatus !== undefined || pickup.committed_effect !== undefined
          || (mcpDraft ? pickup.private_mcp_read !== undefined : pickup.private_mcp_read !== true || pickup.mcp_setup_draft !== undefined)))
        || (outlookStatus !== undefined && ((pickup.kind !== "answer" && !statusQuestion) || pickup.private_calendar !== undefined
          || pickup.private_gmail !== undefined || pickup.committed_effect !== undefined
          || !OUTLOOK_INBOX_STATUSES.has(outlookStatus)))
        || (outlookStatus === "complete" ? (!outlookResult || Boolean(outlookResult.question) !== statusQuestion)
          : pickup.outlook_inbox_result !== undefined)
        || (pickup.committed_effect !== undefined && (!pickup.committed_effect
          || pickup.committed_effect.kind !== "scheduled_task_cancelled"
          || typeof pickup.committed_effect.name !== "string"
          || typeof pickup.committed_effect.schedule_id !== "string"
          || typeof pickup.committed_effect.execution_may_have_started !== "boolean"))) {
      throw new Error("The answer could not be confirmed. It will not be fetched again automatically.");
    }
    const provider = pickup.private_gmail ? "gmail" : pickup.private_calendar ? "calendar" : undefined;
    pending.acknowledgementToken = pickup.acknowledgement_token;
    pending.privateDraftPending = provider !== undefined || outlookStatus === "complete"
      || pickup.private_gmail_count === true || pickup.private_mcp_read === true || pickup.private_history_read === true;
    // The daemon checks these sources again during acknowledgement. Hold the
    // private contents until it confirms the history write.
    if (pending.privateDraftPending) await this.acknowledge(pending, events?.onAcknowledged);
    if (events?.onPrivateHistory && (provider || pickup.private_history_read || pickup.private_gmail_count)) {
      events.onPrivateHistory();
      return false;
    }
    if (provider) {
      const surface = decodePrivateProviderSurface(pickup.private_a2ui, pending.messageId, provider);
      const companion = surface ? decodePrivateCardCompanion(pickup.private_card_companion) : undefined;
      if (companion) {
        onAnswer(pending.messageId, pickup.message, "answer", pickup.committed_effect, provider, surface,
          undefined, undefined, undefined, companion);
      } else onAnswer(pending.messageId, pickup.message, "answer", pickup.committed_effect, provider, surface);
    }
    else if (outlookInbox) {
      const companion = outlookInbox.status === "complete" ? decodePrivateCardCompanion(pickup.private_card_companion) : undefined;
      if (companion) {
        onAnswer(pending.messageId, pickup.message, pickup.kind ?? "answer", undefined, "outlook", undefined, outlookInbox,
          undefined, undefined, companion);
      } else onAnswer(pending.messageId, pickup.message, pickup.kind ?? "answer", undefined, "outlook", undefined, outlookInbox);
    }
    else if (hasMcp) {
      onAnswer(pending.messageId, pickup.message, "answer", undefined, "mcp", undefined, undefined, mcpDraft);
    }
    else if (pickup.committed_effect) onAnswer(pending.messageId, pickup.message, pickup.kind ?? "answer", pickup.committed_effect);
    else if (pickup.kind === "answer" && pickup.action_recovery === "check_device_state") {
      onAnswer(pending.messageId, pickup.message, "answer", undefined, undefined, undefined, undefined, undefined, pickup.action_recovery);
    }
    else if (typeof pickup.reply_language === "string") {
      onAnswer(pending.messageId, pickup.message, pickup.kind ?? "answer", undefined, undefined, undefined,
        undefined, undefined, undefined, undefined, pickup.reply_language);
    } else onAnswer(pending.messageId, pickup.message, pickup.kind ?? "answer");
    if (!pending.privateDraftPending) await this.acknowledge(pending, events?.onAcknowledged);
    return false;
  }

  private stopForWithheldSources(pending: Pending, state: StatusReply | undefined): void {
    if (state?.failure_code !== "source_changed" || (state.status !== "failed" && state.status !== "started_unconfirmed")) return;
    const partial = decodePartialReport(state.failure_recovery);
    if (!partial || partial.interruption !== "source_changed") return;
    this.pending.delete(pending.messageId);
    throw new OwnerRequestFailed(pending.messageId, state.failure_code, undefined, partial);
  }

  private unconfirmedAcknowledgement(pending: Pending): Error {
    if (pending.privateDraftPending) {
      return new Error(separateConversationCopy().language === "es"
        ? "No se pudo confirmar la respuesta privada. Su contenido sigue oculto."
        : "The private reply could not be confirmed. Its contents are still hidden.");
    }
    return new Error("Desktop received the answer, but saving it to conversation history could not be confirmed.");
  }

  /** Retry only a previously received exact token; never repeat pickup or execution. */
  async retryAcknowledgement(): Promise<boolean> {
    const pending = [...this.pending.values()].find((item) => item.pickupStarted && item.acknowledgementToken);
    if (!pending || pending.acknowledgementInFlight) return false;
    await this.acknowledge(pending);
    return !this.pending.has(pending.messageId);
  }

  private async acknowledge(pending: Pending, onAcknowledged?: () => void): Promise<void> {
    if (!pending.acknowledgementToken || pending.acknowledgementInFlight) return;
    pending.acknowledgementInFlight = true;
    try {
      const result = await this.request<StatusReply>("experimental_owner_ack_draft", {
        message_id: pending.messageId, acknowledgement_token: pending.acknowledgementToken,
      });
      this.stopForWithheldSources(pending, result);
      if (result?.status !== "client_acknowledged") throw this.unconfirmedAcknowledgement(pending);
      this.pending.delete(pending.messageId);
    } catch (cause) {
      if (cause instanceof OwnerRequestFailed) throw cause;
      throw this.unconfirmedAcknowledgement(pending);
    } finally {
      pending.acknowledgementInFlight = false;
    }
    onAcknowledged?.();
  }
}
