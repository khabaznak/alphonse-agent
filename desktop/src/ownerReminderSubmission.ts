import type { OwnerRequest } from "./ownerConversation";

export type PendingReminder = { message: string; due_at: string; request_id: string };
export type ReminderState = "pending" | "offered" | "acknowledged" | "cancelled";
type ReminderStorage = Pick<Storage, "getItem" | "setItem" | "removeItem">;
type Cursor = { due_at: string; id: string };

/** Publish only a complete read. An incomplete list cannot retire a visible offer. */
export async function readOpenReminders<T extends { id: string }>(request: OwnerRequest): Promise<{ reminders: T[] }> {
  const rows = new Map<string, T>();
  let cursor: Cursor | undefined;
  for (;;) {
    const page: { reminders: T[]; next_cursor?: Cursor | null } =
      await request("owner_reminder_list", cursor ? { cursor } : {});
    if (!Array.isArray(page?.reminders)) throw Error("owner_reminders_invalid");
    for (const reminder of page.reminders) rows.set(reminder.id, reminder);
    const next = page.next_cursor;
    if (next == null) return { reminders: [...rows.values()] };
    if (!next.id || !next.due_at || (cursor && (next.due_at < cursor.due_at
        || (next.due_at === cursor.due_at && next.id <= cursor.id)))) throw Error("owner_reminder_cursor_invalid");
    cursor = next;
  }
}

function reminderState(value: unknown): ReminderState {
  if (value !== "pending" && value !== "offered" && value !== "acknowledged" && value !== "cancelled") {
    throw new Error("owner_reminder_result_unconfirmed");
  }
  return value;
}

export function readPendingReminder(storage: ReminderStorage, key: string): PendingReminder | null {
  const entry = inspectPendingReminder(storage, key);
  if (entry.unreadable !== undefined) throw new Error("pending_reminder_invalid");
  return entry.pending;
}

export function inspectPendingReminder(storage: ReminderStorage, key: string): { pending: PendingReminder | null; unreadable?: string } {
  const raw = storage.getItem(key); // A storage failure is not evidence of corruption.
  if (raw === null) return { pending: null };
  try { return { pending: parsePendingReminder(raw) }; }
  catch { return { pending: null, unreadable: raw }; }
}

function parsePendingReminder(raw: string): PendingReminder {
  const value: unknown = JSON.parse(raw);
  if (!value || typeof value !== "object") throw new Error("pending_reminder_invalid");
  const item = value as Record<string, unknown>;
  if (Object.keys(item).sort().join(",") !== "due_at,message,request_id"
      || typeof item.message !== "string" || !item.message.trim() || item.message.length > 500
      || typeof item.due_at !== "string" || Number.isNaN(Date.parse(item.due_at))
      || typeof item.request_id !== "string" || !/^[0-9a-f]{32}$/.test(item.request_id)) {
    throw new Error("pending_reminder_invalid");
  }
  return { message: item.message, due_at: item.due_at, request_id: item.request_id };
}

function sameRequest(a: PendingReminder, b: PendingReminder) {
  return a.request_id === b.request_id && a.message === b.message && a.due_at === b.due_at;
}

export function stopTrackingReminder(storage: ReminderStorage, key: string, expected: PendingReminder | string): void {
  const entry = inspectPendingReminder(storage, key);
  if (typeof expected === "string" ? entry.unreadable !== expected : !entry.pending || !sameRequest(entry.pending, expected)) {
    throw new Error("pending_reminder_changed");
  }
  storage.removeItem(key);
}

export function persistPendingReminder(storage: ReminderStorage, key: string, item: PendingReminder): void {
  const current = readPendingReminder(storage, key);
  if (current && !sameRequest(current, item)) throw new Error("pending_reminder_changed");
  storage.setItem(key, JSON.stringify(item));
  const recorded = readPendingReminder(storage, key);
  if (!recorded || !sameRequest(recorded, item)) throw new Error("pending_reminder_unavailable");
}

export async function submitPendingReminder(request: OwnerRequest, storage: ReminderStorage,
                                            key: string, item: PendingReminder): Promise<ReminderState> {
  // Store the exact operation before dispatch; a restart only reveals the
  // pending request and never automatically repeats it.
  persistPendingReminder(storage, key, item);
  const result = await request<{ id?: unknown; due_at?: unknown; state?: unknown }>("owner_reminder_create", item);
  if (typeof result?.id !== "string" || !/^[0-9a-f]{32}$/.test(result.id)
      || typeof result.due_at !== "string" || Date.parse(result.due_at) !== Date.parse(item.due_at)) {
    throw new Error("owner_reminder_result_unconfirmed");
  }
  const state = reminderState(result.state);
  stopTrackingReminder(storage, key, item);
  return state;
}

export async function reconcilePendingReminder(request: OwnerRequest, storage: ReminderStorage,
                                               key: string, item: PendingReminder): Promise<ReminderState | null> {
  const result = await request<{ reminder?: { id?: unknown; message?: unknown; due_at?: unknown; state?: unknown } | null }>(
    "owner_reminder_lookup", { request_id: item.request_id });
  const found = result?.reminder;
  if (!found) return null;
  if (typeof found.id !== "string" || !/^[0-9a-f]{32}$/.test(found.id)
      || found.message !== item.message || typeof found.due_at !== "string"
      || Date.parse(found.due_at) !== Date.parse(item.due_at)) {
    throw new Error("owner_reminder_result_conflict");
  }
  const state = reminderState(found.state);
  stopTrackingReminder(storage, key, item);
  return state;
}
