/** Locally observed terminal failures; these never authorize a retry or change daemon state. */
export type FailureRecovery = { reply: string; language: string; activity?: { label: string; detail: string } };
export type ConversationFailureRecord = { messageId: string; failureCode: string; dismissed: boolean; recovery?: FailureRecovery };
const scheduleFailureCodes = {
  supplied_time_unusable: "prerequisite_unavailable",
  time_unresolved: "prerequisite_unavailable",
  reply_time_unresolved: "unsupported_operation",
  reply_question_consumed: "unsupported_operation",
  reply_question_stale: "source_changed",
} as const;

export type ScheduleFailure = keyof typeof scheduleFailureCodes;
export type ScheduleNotice = { reason: ScheduleFailure; replyTo?: string };

export function decodeScheduleNotice(code: unknown, reason: unknown, replyTo?: unknown): ScheduleNotice | undefined {
  if (typeof reason !== "string" || !Object.hasOwn(scheduleFailureCodes, reason)) return;
  const failure = reason as ScheduleFailure;
  if (code !== scheduleFailureCodes[failure]) return;
  if (failure === "reply_time_unresolved" && typeof replyTo === "string" && /^[0-9a-f]{32}$/.test(replyTo)) {
    return { reason: failure, replyTo };
  }
  return { reason: failure };
}

const storageKey = (user: string) => `alphonse.desktop.conversationFailures.${encodeURIComponent(user)}`;

function boundedText(value: unknown, max: number): value is string {
  return typeof value === "string" && value.trim().length > 0 && Array.from(value).length <= max;
}

/** The checkpoint supplies contextual prose and its display language. */
export function decodeFailureRecovery(value: unknown): FailureRecovery | undefined {
  if (!value || typeof value !== "object") return;
  const { reply, language, activity } = value as Record<string, unknown>;
  if (!boundedText(reply, 1000) || typeof language !== "string" || !/^[a-z]{2,8}(?:-[a-z0-9]{1,8}){0,4}$/i.test(language)) return;
  if (activity && typeof activity === "object") {
    const { label, detail } = activity as Record<string, unknown>;
    if (boundedText(label, 100) && boundedText(detail, 240)) return { reply, language, activity: { label, detail } };
  }
  return { reply, language };
}


export type PartialReportRow =
  | { source: "inventory"; status: "configured"; provider: string; count: number }
  | { source: "inventory"; status: "empty" | "withheld" }
  | { source: "web"; status: "confirmed" | "incomplete"; hostname: string; excerpt: string }
  | { source: "local"; status: "unconfirmed"; count: number; nonzero: number; timed_out: number; interrupted: number }
  | { source: "mcp"; status: "denied"; reason: "effect_reconciliation_required"; lookup?: "home_assistant" }
  | { source: "outlook" | "mcp" | "conversation"; status: "withheld" }
  | { source: "outlook"; status: "confirmed"; count: number; unit: "messages" }
  | { source: "conversation"; status: "incomplete"; scope: "search_matches" | "message"; checked: number; total: number }
  | { source: "conversation"; status: "incomplete"; scope: "message_context"; checked: number; total: number;
      omitted_ranges: [number, number][] }
  | { source: "gmail" | "calendar" | "evidence"; status: "failed" | "pending" | "incomplete" | "confirmed" | "denied" | "withheld" | "unconfirmed";
      count?: number; unit?: "threads" | "messages"; reason?: "credential_busy" | "renewal_required" | "reconnect_required" };
export type PartialCriterionSource = "inventory" | "gmail" | "calendar";
export type PartialReportCriterion = { sources: PartialCriterionSource[] } | { hostname: string; status: "unattempted" };
export type PartialReport = { kind: "partial"; interruption: string; rows: PartialReportRow[]; open_checks: number;
  open_criteria: PartialReportCriterion[];
  unresolved_action: boolean; next_action: "open_integrations" | "open_gmail_settings" | null;
  scope_unverified?: true; language?: "en" | "es" };

function naturalNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isSafeInteger(value) && value >= 0;
}

function hostnameLabel(hostname: unknown): hostname is string {
  return typeof hostname === "string" && hostname.length <= 253
    && /^(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z][a-z0-9-]{0,62}$/.test(hostname);
}

function decodePartialReportRow(value: unknown): PartialReportRow | undefined {
  if (!value || typeof value !== "object") return;
  const { source, status, provider, count, unit, reason } = value as Record<string, unknown>;
  if (source === "inventory") {
    if (status === "empty" || status === "withheld") return { source, status };
    if (status === "configured" && typeof provider === "string" && /^[a-z][a-z0-9_-]{0,63}$/.test(provider) && naturalNumber(count)) {
      return { source, status, provider, count };
    }
    return;
  }
  if (source === "web") {
    const { hostname, excerpt } = value as Record<string, unknown>;
    if ((status === "confirmed" || status === "incomplete") && hostnameLabel(hostname)
      && boundedText(excerpt, 240) && !/[\p{C}]/u.test(excerpt) && !excerpt.includes("://")) {
      return { source, status, hostname, excerpt };
    }
    return;
  }
  if (status === "withheld" && (source === "outlook" || source === "mcp" || source === "conversation")) return { source, status };
  if (source === "local" && status === "unconfirmed") {
    const { nonzero, timed_out, interrupted } = value as Record<string, unknown>;
    if (naturalNumber(count) && count > 0 && naturalNumber(nonzero) && naturalNumber(timed_out)
        && naturalNumber(interrupted) && nonzero + timed_out + interrupted <= count) {
      return { source, status, count, nonzero, timed_out, interrupted };
    }
    return;
  }
  if (source === "mcp" && status === "denied" && reason === "effect_reconciliation_required") {
    return (value as Record<string, unknown>).lookup === "home_assistant"
      ? { source, status, reason, lookup: "home_assistant" } : { source, status, reason };
  }
  if (source === "outlook" && status === "confirmed" && naturalNumber(count) && unit === "messages") return { source, status, count, unit };
  if (source === "conversation") {
    const { scope, checked, total, omitted_ranges } = value as Record<string, unknown>;
    if (status !== "incomplete" || !naturalNumber(checked) || !naturalNumber(total) || checked >= total) return;
    if (scope === "search_matches" || scope === "message") return { source, status, scope, checked, total };
    if (scope !== "message_context" || !Array.isArray(omitted_ranges) || omitted_ranges.length === 0) return;
    const ranges: [number, number][] = [];
    let previousEnd = -1;
    let omitted = 0;
    for (const range of omitted_ranges) {
      if (!Array.isArray(range) || range.length !== 2) return;
      const [start, end] = range;
      if (!naturalNumber(start) || !naturalNumber(end) || start <= previousEnd || start >= end || end > total) return;
      ranges.push([start, end]);
      previousEnd = end;
      omitted += end - start;
    }
    if (checked === total - omitted) return { source, status, scope, checked, total, omitted_ranges: ranges };
    return;
  }
  if (source !== "gmail" && source !== "calendar" && source !== "evidence") return;
  if (status !== "failed" && status !== "pending" && status !== "incomplete" && status !== "confirmed"
    && status !== "denied" && status !== "withheld" && !(source === "evidence" && status === "unconfirmed")) return;
  return { source, status,
    ...(source === "gmail" && status === "confirmed" && naturalNumber(count) && (unit === "threads" || unit === "messages") ? { count, unit } : {}),
    ...(status === "failed" && (reason === "credential_busy" || reason === "renewal_required" || reason === "reconnect_required") ? { reason } : {}),
  };
}

function decodeOpenCriteria(value: unknown, rows: PartialReportRow[], count: number): PartialReport["open_criteria"] {
  if (!Array.isArray(value)) return [];
  const available = new Set(rows.filter(row => row.status !== "withheld").map(row => row.source));
  if (rows.some(row => row.source === "inventory" && row.status === "withheld")) available.delete("inventory");
  const verified: PartialReport["open_criteria"] = [];
  const seen = new Set<string>();
  for (const item of value) {
    if (verified.length === count) break;
    if (!item || typeof item !== "object") continue;
    const { hostname, status } = item as Record<string, unknown>;
    if (status === "unattempted" && hostnameLabel(hostname)) {
      if (!seen.has(hostname)) verified.push({ hostname, status });
      seen.add(hostname);
      continue;
    }
    if (!Array.isArray(item.sources) || !item.sources.length) continue;
    const sources = [...new Set<unknown>(item.sources)].filter((source): source is PartialCriterionSource =>
      (source === "inventory" || source === "gmail" || source === "calendar") && available.has(source)).sort();
    if (sources.length !== item.sources.length) continue;
    const key = sources.join(",");
    if (!seen.has(key)) verified.push({ sources });
    seen.add(key);
  }
  return verified;
}

type GmailReviewDisposition = "gmail_review_access_changed" | "gmail_review_stopped" | "gmail_review_interrupted";

export function isGmailReviewDisposition(value: string): value is GmailReviewDisposition {
  return value === "gmail_review_access_changed" || value === "gmail_review_stopped" || value === "gmail_review_interrupted";
}

export function decodePartialReport(value: unknown): PartialReport | undefined {
  if (!value || typeof value !== "object") return;
  const { kind, interruption, rows, open_checks, open_criteria, unresolved_action, next_action, scope_unverified, language } =
    value as Record<string, unknown>;
  if (kind !== "partial" || typeof interruption !== "string" || !/^[a-z_]{1,80}$/.test(interruption)
    || !Array.isArray(rows) || !naturalNumber(open_checks) || typeof unresolved_action !== "boolean") return;
  if (isGmailReviewDisposition(interruption)) {
    return { kind, interruption, scope_unverified: true, rows: [], open_checks: 0, open_criteria: [],
      unresolved_action: false,
      next_action: interruption === "gmail_review_access_changed" && next_action === "open_gmail_settings"
        ? next_action : null };
  }
  const tokenStop = scope_unverified === true && ["input_budget_limit", "output_budget_limit", "model_provider_quota"].includes(interruption);
  const decodedRows = rows.map(decodePartialReportRow).filter((row): row is PartialReportRow => row !== undefined);
  const gmailWithheld = interruption === "source_changed"
    && decodedRows.some(row => row.source === "gmail" && row.status === "withheld");
  const verifiedRows = decodedRows.filter(row =>
    row.source !== "web" || tokenStop || (gmailWithheld && row.status === "confirmed"));
  const accountProblems = verifiedRows.filter(row => row.status === "failed"
    && (row.reason === "renewal_required" || row.reason === "reconnect_required"));
  const action = next_action === "open_gmail_settings" && accountProblems.some(row => row.source === "gmail")
    || next_action === "open_integrations" && accountProblems.length > 0 ? next_action : null;
  return {
    kind, interruption, rows: verifiedRows, open_checks, unresolved_action,
    open_criteria: decodeOpenCriteria(open_criteria, verifiedRows, open_checks), next_action: action,
    ...(tokenStop ? { scope_unverified: true } : {}),
    ...(language === "en" || language === "es" ? { language } : {}),
  };
}

export function readConversationFailures(storage: Storage, user: string): ConversationFailureRecord[] {
  if (!user) return [];
  try {
    const parsed: unknown = JSON.parse(storage.getItem(storageKey(user)) || "[]");
    if (!Array.isArray(parsed)) return [];
    return parsed.filter((item): item is ConversationFailureRecord => item !== null && typeof item === "object"
      && typeof item.messageId === "string" && /^[0-9a-f]{32}$/.test(item.messageId)
      && typeof item.failureCode === "string" && /^[a-z_]{0,80}$/.test(item.failureCode)
      && typeof item.dismissed === "boolean").map(({ messageId, failureCode, dismissed }) => ({ messageId, failureCode, dismissed }));
  } catch { return []; }
}

export function saveConversationFailures(storage: Storage, user: string, records: ConversationFailureRecord[]): boolean {
  if (!user) return false;
  try {
    // Recovery can contain household context. Persist only the local notice state.
    storage.setItem(storageKey(user), JSON.stringify(records.map(({ messageId, failureCode, dismissed }) => ({ messageId, failureCode, dismissed }))));
    return true;
  }
  catch { return false; }
}
