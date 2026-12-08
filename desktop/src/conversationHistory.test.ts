import { describe, expect, it } from "vitest";
import { desktopHistoryMessages, mergeFreshConversationHistory, orderConversationMessages, refreshCheckedConversationHistory } from "./conversationHistory";
import type { ChatMessage } from "./types";

describe("mergeFreshConversationHistory", () => {
  it("uses freshly loaded cross-channel history instead of a stale project cache", () => {
    const fresh: ChatMessage[] = [
      { id: "desktop-1", role: "user", content: "Earlier Desktop turn", source: "desktop" },
      { id: "telegram-1", role: "user", content: "New Telegram turn", source: "telegram-home" },
      { id: "telegram-2", role: "assistant", content: "New Telegram response", source: "telegram-home" },
    ];

    expect(mergeFreshConversationHistory(fresh, [])).toEqual(fresh);
  });

  it("preserves a message received while history is being reloaded without duplicating it", () => {
    const fresh: ChatMessage[] = [
      { id: "telegram-1", role: "user", content: "Telegram turn", source: "telegram-home" },
    ];
    const pending: ChatMessage[] = [
      { id: "desktop-local", role: "user", content: "Desktop turn sent during reload" },
      { id: "telegram-1", role: "user", content: "Telegram turn", source: "telegram-home" },
    ];

    expect(mergeFreshConversationHistory(fresh, pending)).toEqual([
      pending[0],
      ...fresh,
    ]);
  });

  it("orders user, steering, and assistant messages by authoritative sequence", () => {
    const messages: ChatMessage[] = [
      { id: "welcome", role: "assistant", content: "Welcome" },
      { id: "user-2", role: "user", content: "Steering", sequence: 12 },
      { id: "assistant-1", role: "assistant", content: "Done", sequence: 13 },
      { id: "user-1", role: "user", content: "Start", sequence: 11 },
    ];

    expect(orderConversationMessages(messages).map((message) => message.id)).toEqual([
      "user-1",
      "user-2",
      "assistant-1",
      "welcome",
    ]);
  });

  it("uses timestamps to position a question backfilled after its answer", () => {
    const messages: ChatMessage[] = [
      { id: "answer", role: "user", content: "The token is configured.", sequence: 12, created_at: "2026-08-22T05:54:00Z" },
      { id: "question", role: "assistant", content: "Where is the token?", sequence: 14, created_at: "2026-08-22T05:53:00Z" },
      { id: "final", role: "assistant", content: "I found it.", sequence: 13, created_at: "2026-08-22T05:57:00Z" },
    ];

    expect(orderConversationMessages(messages).map((message) => message.id)).toEqual(["question", "answer", "final"]);
  });

  it("keeps repeated identical messages when their canonical ids differ", () => {
    const repeated: ChatMessage[] = [
      { id: "one", role: "user", content: "Continue", sequence: 1 },
      { id: "two", role: "user", content: "Continue", sequence: 2 },
    ];

    expect(mergeFreshConversationHistory([repeated[0]], [repeated[1]])).toEqual(repeated);
  });

  it("deduplicates the same live and historical message by canonical id", () => {
    const historical: ChatMessage = { id: "assistant-1", role: "assistant", content: "Done", sequence: 2 };
    const live: ChatMessage = { ...historical, source: "desktop" };

    expect(mergeFreshConversationHistory([historical], [live])).toEqual([historical]);
  });

  it("keeps the server's accepted request when it arrives during a history reload", () => {
    const durable: ChatMessage = { id: "a".repeat(32), role: "user", content: "Hello", sequence: 17,
      created_at: "2026-11-16T05:59:59Z", source: "desktop" };
    const optimistic: ChatMessage = { id: durable.id, role: "user", content: "Hello",
      created_at: "2026-11-16T06:00:01Z" };
    expect(mergeFreshConversationHistory([durable], [optimistic])).toEqual([durable]);
  });

  it("retains a private agenda during a live refresh and shows the receipt on a fresh load", () => {
    const receipt: ChatMessage = { id: "owner:calendar", role: "assistant", content: "Calendar results displayed privately", sequence: 7 };
    const pickup: ChatMessage = { id: receipt.id, role: "assistant", content: "Synthetic appointment", private_reply_owner: "owner" };
    expect(mergeFreshConversationHistory([receipt], [pickup])).toEqual([{ ...receipt, content: pickup.content, private_reply_owner: "owner" }]);
    expect(mergeFreshConversationHistory([receipt], [])).toEqual([receipt]);
  });

  it("retains Outlook recovery only while the owner-scoped pickup is live", () => {
    const receipt: ChatMessage = { id: "owner:outlook", role: "assistant", content: "Inbox status displayed privately", sequence: 8 };
    const pickup: ChatMessage = { id: receipt.id, role: "assistant", content: "Refresh Microsoft access",
      private_reply_owner: "owner", private_outlook_inbox: { status: "refresh_required" } };
    expect(mergeFreshConversationHistory([receipt], [pickup])).toEqual([{ ...receipt, ...pickup }]);
    expect(mergeFreshConversationHistory([receipt], [])).toEqual([receipt]);
  });
});

it("orders late unsequenced deliveries chronologically and deterministically", () => {
  const messages: ChatMessage[] = [
    { id: "answer", role: "user", content: "Answer", sequence: 2, created_at: "2026-11-06T01:51:00Z" },
    { id: "later", role: "assistant", content: "Later", sequence: 3, created_at: "2026-11-06T01:53:00Z" },
    { id: "question:q", role: "assistant", content: "Question", created_at: "2026-11-06T01:47:00Z" },
    { id: "invalid", role: "assistant", content: "Unknown", created_at: "invalid" },
  ];
  const history = mergeFreshConversationHistory(messages.slice(0, 2), messages.slice(2));
  expect(history.map((message) => message.id)).toEqual(["question:q", "answer", "later", "invalid"]);
  expect(orderConversationMessages([...history].reverse())).toEqual(history);
  expect(mergeFreshConversationHistory(history, [messages[2]])).toEqual(history);
});

it("keeps a device-state check only from verified history on its original request", () => {
  const original: ChatMessage = { id: "a".repeat(32), role: "user", source: "desktop", content: "Original request",
    action_recovery: "check_device_state" };
  expect(desktopHistoryMessages({ private_cards_checked: true, messages: [original] }, "owner")[0].action_recovery)
    .toBe("check_device_state");
  expect(desktopHistoryMessages({ messages: [original] }, "owner")[0].action_recovery).toBeUndefined();
  const fresh = desktopHistoryMessages({ private_cards_checked: true, messages: [{ ...original, action_recovery: undefined }] }, "owner");
  expect(mergeFreshConversationHistory(fresh, [original])[0].action_recovery).toBeUndefined();
});

it("drops an omitted durable source and rejects a stale live copy of its checked reply", () => {
  const deleted: ChatMessage = { id: "deleted-source", role: "user", content: "Private source", sequence: 1 };
  const withdrawn: ChatMessage = { id: "owner:reply", role: "assistant", content: "The earlier source is unavailable.", sequence: 2 };
  const stale: ChatMessage = { ...withdrawn, content: "Private source", private_reply_owner: "owner" };
  const pending: ChatMessage = { id: "a".repeat(32), role: "user", content: "Another request" };
  expect(refreshCheckedConversationHistory([withdrawn], [deleted, stale], [stale, pending])).toEqual([withdrawn, pending]);
});
