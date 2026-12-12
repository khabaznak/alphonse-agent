import { describe, expect, it } from "vitest";
import { buildConversationTimeline } from "./conversationTimeline";
import type { ChatMessage } from "./types";

describe("buildConversationTimeline", () => {
  const user: ChatMessage = { id: "user-1", role: "user", content: "Start", sequence: 1 };
  const final: ChatMessage = { id: "assistant-1", role: "assistant", content: "Done", sequence: 2 };

  it("shows the CAPD entry while its final response is pending", () => {
    const items = buildConversationTimeline(
      [user, final],
      ["task-1"],
      { "task-1": final },
      {},
    );

    expect(items.map((item) => [item.kind, item.key])).toEqual([
      ["message", "message:user-1"],
      ["progress", "task:task-1"],
    ]);
  });

  it("graduates a completed CAPD response into the normal timeline exactly once", () => {
    const items = buildConversationTimeline(
      [user, final],
      [],
      {},
      { "assistant-1": "task-1" },
    );

    expect(items.map((item) => [item.kind, item.key])).toEqual([
      ["message", "message:user-1"],
      ["message", "task:task-1"],
    ]);
    expect(items.filter((item) => item.kind === "message" && item.message.id === final.id)).toHaveLength(1);
  });
});

it("keeps an older task log with its request when a receipt and acknowledgement arrive", () => {
  const items = buildConversationTimeline([
    { id: "repair", role: "user", content: "Repair the artifact", sequence: 1 },
    { id: "failed", role: "assistant", content: "Could not repair it", sequence: 2 },
    { id: "receipt", role: "user", content: "Dinner receipt", sequence: 3 },
    { id: "ack", role: "assistant", content: "I will read the receipt", sequence: 4 },
  ], ["repair", "receipt"], {}, {});
  expect(items.map((item) => item.key)).toEqual([
    "message:repair", "task:repair", "message:failed", "message:receipt", "task:receipt", "message:ack",
  ]);
});

it("places an archived task from a previous day before today's receipt conversation", () => {
  const items = buildConversationTimeline([
    { id: "receipt", role: "user", content: "Dinner receipt", created_at: "2026-01-02T10:00:00Z" },
    { id: "ack", role: "assistant", content: "I will read the receipt", created_at: "2026-01-02T10:01:00Z" },
  ], ["yesterday-repair", "receipt"], {}, {}, ["yesterday-repair"], { "yesterday-repair": { created_at: "2026-01-01T00:00:00Z" } });
  expect(items.map((item) => item.key)).toEqual([
    "task:yesterday-repair", "message:receipt", "task:receipt", "message:ack",
  ]);
});

it("places unanchored active and archived logs by request time", () => {
  const messages: ChatMessage[] = [
    { id: "one", role: "user", content: "One", created_at: "2026-01-02T10:00:00Z" },
    { id: "two", role: "assistant", content: "Two", created_at: "2026-01-02T12:00:00Z" },
  ];
  const metadata = { earlier: { created_at: "2026-01-01T23:00:00Z" }, between: { created_at: "2026-01-02T11:00:00Z" } };
  expect(buildConversationTimeline(messages, ["between", "earlier"], {}, {}, ["earlier"], metadata).map((item) => item.key)).toEqual([
    "task:earlier", "message:one", "task:between", "message:two",
  ]);
});

it("places a Calendar approval between its request and newer conversation", () => {
  const messages: ChatMessage[] = [
    { id: "propose", role: "user", content: "Move the workshop", created_at: "2026-11-28T14:00:00Z" },
    { id: "later", role: "user", content: "What is next?", created_at: "2026-11-28T16:00:00Z" },
  ];
  const receipt = {
    id: "approved", approved_at: "2026-11-28T15:00:00Z", event_title: "Workshop",
    event_start: "2026-12-01", event_end: "2026-12-02", recurrence_scope: "event", changes: { location: "Room B" },
  };
  expect(buildConversationTimeline(messages, [], {}, {}, [], {}, [receipt]).map(item => item.key))
    .toEqual(["message:propose", "calendar-receipt:approved", "message:later"]);
});

it("binds Work log placement to a visible desktop request and its owner reply ID across intervening turns", () => {
  const request: ChatMessage = { id: "a".repeat(32), role: "user", source: "desktop", content: "First request", sequence: 1 };
  const interleaved: ChatMessage = { id: "b".repeat(32), role: "user", content: "Newer request", sequence: 2 };
  const reply: ChatMessage = { id: `owner:${request.id}`, role: "assistant", content: "Answer to first request", sequence: 3 };
  const items = buildConversationTimeline([reply, interleaved, request], [], {}, {}, [], {}, [], { owner: "owner", keepBesideRequest: [] });
  expect(items).toMatchObject([
    { message: request, workLogPlacement: { kind: "after-reply" } },
    { message: interleaved },
    { message: reply, workLogPlacement: { kind: "reply", request } },
  ]);
  expect(items[1]).not.toHaveProperty("workLogPlacement");
  const durable = { ...reply, source: "desktop", private_reply_owner: "owner" };
  expect(buildConversationTimeline([request, durable], [], {}, {}, [], {}, [], { owner: "owner", keepBesideRequest: [] })[1])
    .toMatchObject({ workLogPlacement: { kind: "reply", request } });
});

it("keeps Work logs with active, failed, and partial requests and requires an authorized visible reply", () => {
  const request: ChatMessage = { id: "c".repeat(32), role: "user", source: "desktop", content: "Request" };
  const reply: ChatMessage = { id: `owner:${request.id}`, role: "assistant", source: "desktop", content: "Answer" };
  const active = { owner: "owner", keepBesideRequest: [request.id] };
  const settled = { owner: "owner", keepBesideRequest: [] };
  const examples: { messages: ChatMessage[]; placement?: typeof active; pending?: Record<string, ChatMessage> }[] = [
    { messages: [request, reply], placement: active },
    { messages: [{ ...request, failure_code: "answer_unverified" }, reply], placement: settled },
    { messages: [{ ...request, failure_recovery: { kind: "partial" } }, reply], placement: settled },
    { messages: [request, reply], placement: settled, pending: { task: reply } },
    { messages: [request, { ...reply, private_reply_owner: "different-owner" }], placement: settled },
    { messages: [{ ...request, source: "telegram" }, reply], placement: settled },
    { messages: [request, { ...reply, role: "system" }], placement: settled },
    { messages: [request, { ...reply, id: "different-reply" }], placement: settled },
    { messages: [reply], placement: settled },
    { messages: [request, reply] },
  ];
  for (const { messages, placement, pending = {} } of examples) {
    expect(buildConversationTimeline(messages, [], pending, {}, [], {}, [], placement)
      .every((item) => !("workLogPlacement" in item))).toBe(true);
  }
});
