import type { OwnerRequest } from "./ownerConversation";
import type { CommittedEffect } from "./types";

export type OwnerDeferral = { resume_at: string; condition: string; can_abandon: boolean };
const messageIdPattern = /^[0-9a-f]{32}$/;
const scheduleIdPattern = /^scheduled_task_[0-9a-f]{16}$/;
export const ownerRecoveryBatchSize = 150;

function isTimestamp(value: unknown): value is string {
  return typeof value === "string" && value.length <= 40
    && /^\d{4}-\d{2}-\d{2}T.*(?:Z|[+-]\d{2}:\d{2})$/.test(value) && Number.isFinite(Date.parse(value));
}

/** Only the peer-verified server can return the current owner's requests. */
export type OwnerRecoveryItem = {
  message_id: string;
  prompt: string;
  status: string;
  can_abandon: boolean;
  can_cancel_active?: boolean;
  channel?: "desktop" | "telegram";
  requested_at?: string;
  reminder_due_at?: string;
  can_dismiss?: boolean;
  dismissed?: boolean;
  committed_effect?: CommittedEffect;
} & Partial<OwnerDeferral>;

export function decodeOwnerDeferral(value: unknown): OwnerDeferral | undefined {
  if (!value || typeof value !== "object") return undefined;
  const { resume_at, condition, can_abandon } = value as Record<string, unknown>;
  if (!isTimestamp(resume_at)
      || typeof condition !== "string" || !condition.trim()) return undefined;
  return { resume_at, condition, can_abandon: can_abandon === true };
}

export function sameOwnerDeferral(left: OwnerDeferral | undefined, right: OwnerDeferral | undefined): boolean {
  return left?.resume_at === right?.resume_at && left?.condition === right?.condition;
}

export function formatOwnerDeferralTime(instant: string, timezone: string, language: string): string {
  const options = { dateStyle: "medium", timeStyle: "short" } as const;
  let formatter: Intl.DateTimeFormat;
  try {
    formatter = new Intl.DateTimeFormat(language, { ...options, timeZone: timezone });
  } catch {
    formatter = new Intl.DateTimeFormat(language, { ...options, timeZone: "UTC" });
  }
  return `${formatter.format(new Date(instant))} (${formatter.resolvedOptions().timeZone})`;
}

export function ownerDeferralCopy() {
  const locale = typeof navigator === "undefined" ? "en" : navigator.language;
  return locale?.split("-")[0].toLowerCase() === "es" ? {
    language: "es",
    title: "En espera hasta la próxima comprobación",
    condition: "Condición para continuar",
    review: "Revisar o detener la solicitud",
    reviewOnly: "Revisar la solicitud",
    stop: "Detener solicitud",
    confirm: "¿Detener esta solicitud?",
    consequence: "Alphonse dejará de comprobar esta condición. Los registros de lo ya realizado se conservan.",
    busy: "Deteniendo…",
    keep: "Mantener la solicitud",
  } : {
    language: "en",
    title: "Waiting until the next check",
    condition: "Condition for continuing",
    review: "Review or stop request",
    reviewOnly: "Review request",
    stop: "Stop request",
    confirm: "Stop this request?",
    consequence: "Alphonse will stop checking this condition. Earlier work stays recorded.",
    busy: "Stopping…",
    keep: "Keep request",
  };
}

export async function listOwnerRecovery(request: OwnerRequest): Promise<OwnerRecoveryItem[]> {
  type RecoveryList = { items: OwnerRecoveryItem[] };
  let result: RecoveryList;
  try {
    result = await request<RecoveryList>("experimental_owner_recovery_list", { include_triage: true });
  } catch (cause) {
    if (!(cause instanceof Error) || !cause.message.includes("owner_recovery_payload_denied")) throw cause;
    result = await request<RecoveryList>("experimental_owner_recovery_list", {});
  }
  if (!result || !Array.isArray(result.items) || result.items.some((item) =>
    !item || typeof item.message_id !== "string" || typeof item.prompt !== "string"
      || (!messageIdPattern.test(item.message_id) && !(scheduleIdPattern.test(item.message_id)
        && (item.channel === undefined || item.channel === "telegram") && item.can_abandon === false
        && ["telegram_delivery_unconfirmed", "telegram_reconciliation_required"].includes(item.status)))
      || (item.reminder_due_at !== undefined && (!scheduleIdPattern.test(item.message_id) || !isTimestamp(item.reminder_due_at)))
      || typeof item.status !== "string" || typeof item.can_abandon !== "boolean"
      || (item.can_cancel_active !== undefined && typeof item.can_cancel_active !== "boolean")
      || (item.can_cancel_active === true && (item.status !== "pending" || item.can_abandon))
      || (item.channel !== undefined && item.channel !== "desktop" && item.channel !== "telegram")
      || (item.requested_at !== undefined && !isTimestamp(item.requested_at))
      || (item.can_dismiss !== undefined && typeof item.can_dismiss !== "boolean")
      || (item.dismissed !== undefined && typeof item.dismissed !== "boolean")
      || (item.status === "deferred" && !decodeOwnerDeferral(item))
      || (item.committed_effect !== undefined && (!item.committed_effect
        || item.committed_effect.kind !== "scheduled_task_cancelled"
        || typeof item.committed_effect.schedule_id !== "string"
        || typeof item.committed_effect.name !== "string"
        || typeof item.committed_effect.execution_may_have_started !== "boolean")))) {
    throw new Error("Unfinished requests could not be checked.");
  }
  return result.items;
}

type RecoveryTriageChange = { dismissed: true; expectedStatuses: Record<string, string> } | { dismissed: false };

export async function triageOwnerRecovery(request: OwnerRequest, messageIds: string[], change: RecoveryTriageChange): Promise<void> {
  const { dismissed } = change;
  const expected = new Set(messageIds);
  if (!expected.size || expected.size > ownerRecoveryBatchSize || expected.size !== messageIds.length
      || messageIds.some(id => !messageIdPattern.test(id) && !scheduleIdPattern.test(id))
      || (change.dismissed && (Object.keys(change.expectedStatuses).length !== expected.size
        || messageIds.some(id => !Object.hasOwn(change.expectedStatuses, id) || !change.expectedStatuses[id])))) {
    throw new Error("The selected requests could not be updated.");
  }
  const result = await request<{ message_ids: string[]; dismissed: boolean }>("experimental_owner_recovery_triage", {
    message_ids: messageIds, dismissed, ...(change.dismissed ? { expected_statuses: change.expectedStatuses } : {}),
  });
  if (result?.dismissed !== dismissed || !Array.isArray(result.message_ids) || result.message_ids.length !== expected.size
      || new Set(result.message_ids).size !== expected.size || !result.message_ids.every(id => expected.has(id))) {
    throw new Error("The selected requests could not be updated.");
  }
}

export async function stopOwnerReadback(request: OwnerRequest, messageId: string): Promise<void> {
  if (!messageIdPattern.test(messageId)) throw new Error("This request could not be stopped.");
  const result = await request<{ status?: string }>("experimental_owner_stop_readback", { message_id: messageId });
  if (result?.status !== "cancel_requested") throw new Error("This request could not be stopped.");
}

/** This runs only in response to the owner's explicit button action. */
export async function abandonOwnerRequest(request: OwnerRequest, messageId: string): Promise<string> {
  if (!messageIdPattern.test(messageId)) throw new Error("This request could not be stopped.");
  const result = await request<{ status: string; delivery_status: string }>("experimental_owner_abandon", { message_id: messageId });
  if (result?.status !== "abandoned" || !["unconfirmed", "no_pickup_recorded"].includes(result.delivery_status)) {
    throw new Error("This request could not be stopped.");
  }
  return result.delivery_status;
}
