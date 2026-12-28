import type { ChatMessage, ConversationImage } from "./types";
import { decodePrivateProviderSurface } from "./a2ui";
import { decodeMcpSetupDraft } from "./mcpSetupDraft";
import { decodeIntegrationDiagnostic } from "./integrationDiagnostic";
import { decodeScheduleNotice } from "./conversationFailures";

type HistoryMessage = Omit<ChatMessage, "integration_diagnostic"> & { images?: unknown; image_event_id?: unknown; integration_diagnostic?: unknown; private_card?: { provider?: unknown; envelopes?: unknown; draft?: unknown; companion?: unknown } };
export type HistoryResponse = { expires_at?: string; messages: HistoryMessage[]; private_cards_checked?: boolean };

export function decodePrivateCardCompanion(value: unknown): string | undefined {
  if (typeof value === "string" && value.trim()) return value;
}

function isImage(file: unknown): file is ConversationImage {
  if (!file || typeof file !== "object") return false;
  const { name, mime_type, position, available } = file as ConversationImage;
  return typeof name === "string" && name.length > 0 && name.length <= 255 && !/[\\/\r\n]/.test(name)
    && typeof mime_type === "string" && /^image\/(jpeg|png|webp|gif)$/.test(mime_type)
    && Number.isInteger(position) && position >= 0 && position < 8 && typeof available === "boolean";
}

export function desktopHistoryMessages(history: HistoryResponse, owner: string): ChatMessage[] {
  return history.messages.map(({ images, image_event_id, imageHistory: _untrusted, private_card: card, schedule_failure, schedule_reply_to, action_recovery: actionRecovery, private_card_companion: _companion, integration_diagnostic: diagnostic, ...rawMessage }) => {
    let message: ChatMessage = rawMessage;
    if (history.private_cards_checked === true && owner && message.role === "user"
      && typeof image_event_id === "string" && image_event_id && image_event_id.length <= 240
      && Array.isArray(images) && images.length && images.length <= 8 && images.every(isImage)
      && new Set(images.map(file => file.position)).size === images.length) {
      message = { ...message, imageHistory: { owner, event: image_event_id, files: images } };
    }
    if (history.private_cards_checked === true && owner && message.role === "user"
      && message.source === "desktop" && /^[0-9a-f]{32}$/.test(message.id)) {
      const refusal = decodeScheduleNotice(message.failure_code, schedule_failure, schedule_reply_to);
      if (refusal) return { ...message, schedule_failure: refusal.reason,
        ...(refusal.replyTo ? { schedule_reply_to: refusal.replyTo } : {}) };
      if (actionRecovery === "check_device_state") return { ...message, action_recovery: actionRecovery };
    }
    if (history.private_cards_checked !== true || !owner || message.role !== "assistant" || message.source !== "desktop"
      || !/^owner:[0-9a-f]{32}$/.test(message.id)) return message;
    const checkedDiagnostic = decodeIntegrationDiagnostic(diagnostic);
    if (checkedDiagnostic) message = { ...message, private_reply_owner: owner, integration_diagnostic: checkedDiagnostic };
    if (card?.provider === "mcp_setup") {
      const draft = decodeMcpSetupDraft(card.draft);
      return draft ? { ...message, private_reply_owner: owner, private_mcp_setup_draft: draft } : message;
    }
    if (card?.provider !== "gmail" && card?.provider !== "calendar") return message;
    const surface = decodePrivateProviderSurface(card.envelopes, message.id.slice(6), card.provider);
    if (!surface) return message;
    const companion = decodePrivateCardCompanion(card.companion);
    return { ...message, private_reply_owner: owner, private_reply_surface: surface,
      ...(companion ? { private_card_companion: companion } : {}) };
  });
}

export function mergeFreshConversationHistory(
  history: ChatMessage[],
  messagesReceivedDuringReload: ChatMessage[],
  checked = false,
): ChatMessage[] {
  const merged = new Map(history.map((message) => [message.id, message]));
  for (const message of messagesReceivedDuringReload) {
    const previous = merged.get(message.id);
    if (!previous) merged.set(message.id, message);
    else if (!checked && message.private_reply_owner && previous.role === "assistant") {
      // A live, owner-scoped provider pickup can include private details. History stores the receipt.
      merged.set(message.id, { ...previous, content: message.content, private_reply_owner: message.private_reply_owner,
        ...(message.private_reply_plain_text ? { private_reply_plain_text: true } : {}),
        ...(message.private_reply_surface ? { private_reply_surface: message.private_reply_surface } : {}),
        ...(message.private_card_companion ? { private_card_companion: message.private_card_companion } : {}),
        ...(message.private_outlook_inbox ? { private_outlook_inbox: message.private_outlook_inbox } : {}),
        ...(message.private_mcp_setup_draft ? { private_mcp_setup_draft: message.private_mcp_setup_draft } : {}) });
    }
  }
  return orderConversationMessages([...merged.values()]);
}

export function refreshCheckedConversationHistory(
  history: ChatMessage[], current: ChatMessage[], receivedDuringRefresh: ChatMessage[],
): ChatMessage[] {
  // The checked history covers the entire selected day. Keep local entries
  // that have no durable Conversation identity and arrivals that raced the read.
  const local = current.filter(message => !message.sequence && !message.private_reply_owner
    && !/^(?:owner:)?[0-9a-f]{32}$/.test(message.id));
  return mergeFreshConversationHistory(history, [...local, ...receivedDuringRefresh], true);
}

export function orderConversationMessages(messages: ChatMessage[]): ChatMessage[] {
  return [...messages].sort(conversationOrder);
}

// Invalid or absent timestamps sort after dated events. Sequence and ID make
// ties deterministic across polling and reloads, regardless of input order.
function conversationOrder(left: ChatMessage, right: ChatMessage): number {
  const leftTime = Date.parse(left.created_at || "");
  const rightTime = Date.parse(right.created_at || "");
  const a = Number.isFinite(leftTime) ? leftTime : Infinity;
  const b = Number.isFinite(rightTime) ? rightTime : Infinity;
  if (a !== b) return a < b ? -1 : 1;
  const leftSequence = left.sequence && left.sequence > 0 ? left.sequence : Infinity;
  const rightSequence = right.sequence && right.sequence > 0 ? right.sequence : Infinity;
  if (leftSequence !== rightSequence) return leftSequence < rightSequence ? -1 : 1;
  return left.id < right.id ? -1 : left.id > right.id ? 1 : 0;
}
