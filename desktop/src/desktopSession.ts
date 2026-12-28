import { useConversationWatch } from "./clientView";
import type { AppearanceContext } from "./skillAppearances";

// Session discovery is independent of connected state. The first authorized
// read establishes the connection and a reconnect must be able to restore it.
export type DesktopSession = {
  daemon_id: string;
  delivery_revision: number;
  active_owner_waiting_message_id: string | null;
  active_owner_readback_message_id: string | null;
  mascot: AppearanceContext;
};

function checkedSession(value: unknown) {
  const data = value as DesktopSession;
  const id = (v: unknown) => v === null || (typeof v === "string" && /^[0-9a-f]{32}$/.test(v));
  if (!data || typeof data.daemon_id !== "string" || !data.daemon_id ||
      !Number.isSafeInteger(data.delivery_revision) || data.delivery_revision < 0 ||
      !id(data.active_owner_waiting_message_id) || !id(data.active_owner_readback_message_id) ||
      typeof data.mascot?.task_id !== "string" || typeof data.mascot.ready !== "boolean") {
    throw new Error("Desktop could not verify the session.");
  }
  return data;
}

export function useDesktopSession(user: string, enabled: boolean) {
  return useConversationWatch(user, "session", {}, enabled, checkedSession);
}
