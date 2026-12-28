import { useConversationWatch } from "./clientView";
import { checkedOwnerQuestions } from "./ownerQuestions";
import type { HistoryResponse } from "./conversationHistory";
import type { OwnerSavedDraft } from "./OwnerSavedDrafts";
import type { OwnerSteer } from "./OwnerSteering";
import type { OwnerFollowup } from "./OwnerFollowups";
import { checkedActivity } from "./activitySnapshot";

type OwnerWork = { drafts: OwnerSavedDraft[]; steering: OwnerSteer[]; followups: OwnerFollowup[] };

function history(value: unknown) {
  const data = value as HistoryResponse;
  if (data?.private_cards_checked !== true || !Array.isArray(data.messages) || data.messages.some(item =>
    !item || typeof item.id !== "string" || typeof item.content !== "string" ||
    typeof item.created_at !== "string" || !Number.isFinite(Date.parse(item.created_at)))) {
    throw new Error("Conversation history could not be verified.");
  }
  return data;
}

function work(value: unknown) {
  const data = value as OwnerWork;
  if (!data || ![data.drafts, data.steering, data.followups].every(items => Array.isArray(items) &&
      items.every(item => item && /^[0-9a-f]{32}$/.test(item.id) && typeof item.prompt === "string")) ||
      data.drafts.some(item => !["unresolved", "submitted", "not_submitted"].includes(item.resolution))) {
    throw new Error("Saved work could not be verified.");
  }
  return data;
}

export function useConversationViews(user: string, day: string, active: boolean) {
  return {
    history: useConversationWatch(user, "conversation", { local_date: day }, active, history),
    questions: useConversationWatch(user, "questions", {}, active, checkedOwnerQuestions),
    work: useConversationWatch(user, "owner_work", {}, active, work),
    activity: useConversationWatch(user, "activity", {}, active, checkedActivity, data => !!data.cards),
  };
}
