import { daemonRequest } from "./api";
import { useClientView } from "./clientView";
import { readOpenReminders } from "./ownerReminderSubmission";
import type { DashboardReminder } from "./workDashboardData";

type Reminder = {
  id: string; channel: "desktop" | "telegram"; message: string; due_at: string;
  state: "pending" | "paused" | "offered" | "unconfirmed" | "accepted";
  series_id?: string | null; origin_at?: string; delegated?: boolean; activity?: string | null;
};
type Snapshot = { owner_id: string; items: Reminder[] };

function checked(snapshot: Snapshot, owner: string) {
  if (!snapshot || snapshot.owner_id !== owner || !Array.isArray(snapshot.items)
      || new Set(snapshot.items.map(item => item.id)).size !== snapshot.items.length
      || !snapshot.items.every(item => typeof item?.message === "string" && !!item.message.trim()
        && Number.isFinite(Date.parse(item.due_at))
        && (!item.origin_at || Number.isFinite(Date.parse(item.origin_at)))
        && (item.channel === "desktop" ? /^[0-9a-f]{32}$/.test(item.id) && ["pending", "paused", "offered"].includes(item.state)
          : item.channel === "telegram" && /^scheduled_task_[0-9a-f]{16}$/.test(item.id)
            && ["pending", "accepted", "unconfirmed"].includes(item.state) && typeof item.delegated === "boolean"
            && (item.activity == null || typeof item.activity === "string")))) throw new Error();
  return snapshot;
}

export function useReminders(owner: string, active = true, forWork = false) {
  const view = useClientView<Snapshot>({
    user: owner, view: "reminders", scope: {}, legacyList: forWork,
    // Phase 1 snapshots omitted recurrence metadata on every Desktop row.
    requiresLegacy: data => forWork && data.items.some(item => item.channel === "desktop" && !("series_id" in item)),
    check: data => checked(data as Snapshot, owner),
    readLegacy: async () => {
      if (!forWork) return daemonRequest<Snapshot>("owner_reminder_snapshot", { user: owner });
      const { reminders } = await readOpenReminders<DashboardReminder>(daemonRequest);
      return { owner_id: owner, items: reminders.map(row => ({
        ...row, channel: "desktop" as const, state: row.paused ? "paused" as const : row.state,
      })) };
    },
  }, active);
  return { ...view, items: view.data?.items };
}
