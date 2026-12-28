import { describe, expect, it, vi } from "vitest";
import { OwnerConversation, ownerAcceptedAt, ownerBusyFor, ownerFailureMessage, ownerUnavailableMessage, type OwnerRequest } from "./ownerConversation";
import { avatarState } from "./layoutState";

const id = "a".repeat(32);
const token = "b".repeat(32);

it("distinguishes known usage overrun from unconfirmed usage", () => {
  expect(ownerFailureMessage("usage_limit_exceeded")).toContain("exceeded");
  expect(ownerFailureMessage("usage_unconfirmed")).toContain("could not be verified");
  expect(ownerFailureMessage("action_limit")).toContain("tool call limit");
});

it("uses the accepted server instant even when the response arrives after midnight", () => {
  const beforeMidnight = "2026-11-16T05:59:59+00:00";
  const responseTime = "2026-11-16T06:00:01Z";
  expect(ownerAcceptedAt(beforeMidnight, responseTime)).toBe(beforeMidnight);
  expect(ownerAcceptedAt(undefined, responseTime)).toBe(responseTime);
  expect(ownerAcceptedAt("2026-11-16T05:59:59", responseTime)).toBe(responseTime);
  expect(ownerAcceptedAt("invalidZ", responseTime)).toBe(responseTime);
});

describe("explicit owner conversation transport", () => {
  it("keeps the request without a working indicator while waiting for a continuation decision", async () => {
    let status = "continuation_paused";
    const request = vi.fn(async (method: string, params?: Record<string, unknown>) => {
      if (method === "experimental_owner_status") return params?.message_id ? { status } : { processing_ready: true };
      if (method === "experimental_owner_ingress") return { message_id: id };
      throw new Error("unexpected request");
    });
    const client = new OwnerConversation(request as OwnerRequest);
    await client.send("Long task");
    await client.poll(() => {});
    expect(client.hasPending()).toBe(true);
    expect(client.isWorking()).toBe(false);
    status = "continuation_accepted";
    await client.poll(() => {});
    expect(client.isWorking()).toBe(true);
    status = "continuation_declined";
    await client.poll(() => {});
    expect(client.hasPending()).toBe(false);
  });

  it.each([
    { phase: "deferred work", background: { status: "deferred", resume_at: "2026-12-03T10:00:00-06:00", condition: "The reference is available" } },
    { phase: "a verified readback", background: { status: "pending", background_readback: true } },
  ])("keeps $phase in the background while a separate request runs", async ({ background }) => {
    const otherId = "c".repeat(32);
    const status = new Map<string, object>([[id, background], [otherId, { status: "pending" }]]);
    const request = vi.fn(async (method: string, params?: Record<string, unknown>) => {
      const messageId = String(params?.message_id ?? "");
      if (method === "experimental_owner_status") return messageId ? status.get(messageId) : { processing_ready: true };
      if (method === "experimental_owner_ingress") return { message_id: params?.prompt === "Wait for the reference" ? id : otherId };
      if (method === "experimental_owner_take_draft") return { message_id: messageId, message: "answer", acknowledgement_token: token, delivery_status: "started_unconfirmed" };
      if (method === "experimental_owner_ack_draft") return { status: "client_acknowledged" };
      throw new Error("unexpected request");
    });
    const client = new OwnerConversation(request as OwnerRequest);
    const seen = vi.fn();
    await client.send("Wait for the reference");
    await client.poll(seen);
    expect(client.blockingState()).toBe("idle");
    expect(client.isWorking()).toBe(false);
    expect(client.activeMessageId()).toBeUndefined();
    await client.send("Independent question");
    status.set(id, { status: "pending" });
    await client.poll(seen);
    expect(client.activeMessageId()).toBe(otherId);
    status.set(otherId, { status: "ready" });
    await client.poll(seen);
    expect(client.blockingState()).toBe("idle");
    status.set(id, { status: "ready" });
    await client.poll(seen);
    await client.poll(seen);
    expect(seen.mock.calls).toEqual([[otherId, "answer", "answer"], [id, "answer", "answer"]]);
    expect(request.mock.calls.filter(([method]) => method === "experimental_owner_take_draft")).toHaveLength(2);
    expect(request.mock.calls.filter(([method]) => method === "experimental_owner_ack_draft").map(([, params]) => params?.message_id))
      .toEqual([otherId, id]);
  });

  it("continues polling independent work while retaining an unconfirmed background acknowledgement", async () => {
    const otherId = "c".repeat(32);
    let deferred = true;
    const request = vi.fn(async (method: string, params?: Record<string, unknown>) => {
      const messageId = String(params?.message_id ?? "");
      if (method === "experimental_owner_status") {
        if (!messageId) return { processing_ready: true };
        if (messageId === id && deferred) return { status: "deferred", resume_at: "2026-12-03T10:00:00Z", condition: "The reference is available" };
        return { status: "ready" };
      }
      if (method === "experimental_owner_ingress") return { message_id: params?.prompt === "Deferred task" ? id : otherId };
      if (method === "experimental_owner_take_draft") return { message_id: messageId, message: "answer", acknowledgement_token: token, delivery_status: "started_unconfirmed" };
      if (method === "experimental_owner_ack_draft" && messageId === otherId) return { status: "client_acknowledged" };
      throw new Error("acknowledgment lost");
    });
    const client = new OwnerConversation(request as OwnerRequest);
    const seen = vi.fn();
    await client.send("Deferred task");
    await client.poll(seen);
    await client.send("Separate task");
    deferred = false;
    await expect(client.poll(seen)).rejects.toThrow("saving it to conversation history");
    expect(seen.mock.calls).toEqual([[id, "answer", "answer"], [otherId, "answer", "answer"]]);
    expect(client.blockingState()).toBe("acknowledgement");
    await expect(client.send("Third task")).rejects.toThrow("saving it to conversation history");
  });

  it("keeps a request pending through polling, scopes it to the conversation, and clears it on acknowledgement", async () => {
    let status = "pending";
    const request = vi.fn(async (method: string, params?: Record<string, unknown>) => {
      if (method === "experimental_owner_status") return params?.message_id ? { status } : { processing_ready: true };
      if (method === "experimental_owner_ingress") return { message_id: id };
      if (method === "experimental_owner_take_draft") return { message_id: id, message: "answer", acknowledgement_token: token, delivery_status: "started_unconfirmed" };
      return { status: "client_acknowledged" };
    });
    const client = new OwnerConversation(request as OwnerRequest);
    const otherMember = new OwnerConversation(request as OwnerRequest);
    await client.send("hello");
    await client.poll(() => {});
    expect(client.isWorking()).toBe(true);
    const snapshot = { conversation: client, busy: client.hasPending() };
    expect(avatarState(true, "", "idle", ownerBusyFor(snapshot, client))).toBe("pending");
    expect(avatarState(false, "", "idle", ownerBusyFor(snapshot, client))).toBe("disconnected");
    expect(ownerBusyFor(snapshot, otherMember)).toBe(false);
    status = "ready";
    await client.poll(() => {});
    expect(client.isWorking()).toBe(false);
    expect(avatarState(true, "", "idle", client.hasPending())).toBe("idle");
  });
  it("binds a reply only when a question was explicitly selected", async () => {
    const request = vi.fn(async (method: string) => method === "experimental_owner_status"
      ? { processing_ready: true } : { message_id: id });
    const client = new OwnerConversation(request as OwnerRequest);
    const questionId = "c".repeat(32);
    await client.send("The blue one", questionId);
    expect(request).toHaveBeenCalledWith("experimental_owner_ingress", {
      prompt: "The blue one", reply_to_message_id: questionId,
    });
  });

  it("submits an explicitly selected failed-request ID separately from question replies", async () => {
    const request = vi.fn(async (method: string) => method === "experimental_owner_status" ? { processing_ready: true } : { message_id: id });
    const client = new OwnerConversation(request as OwnerRequest);
    await client.send("What happened?", undefined, "e".repeat(32));
    expect(request).toHaveBeenCalledWith("experimental_owner_ingress", { prompt: "What happened?", failed_request_message_id: "e".repeat(32) });
  });

  it("reports an explicit pre-enqueue reference rejection without marking submission uncertain", async () => {
    const request = vi.fn(async (method: string) => {
      if (method === "experimental_owner_status") return { processing_ready: true };
      throw new Error("ValueError: owner_failure_reference_unavailable");
    });
    const client = new OwnerConversation(request as OwnerRequest);
    await expect(client.send("reply", undefined, "e".repeat(32))).rejects.toThrow("your draft was not sent");
    expect(client.blockingState()).not.toBe("uncertain");
  });

  it("rejects malformed or conflicting failed-request references before submission", async () => {
    const request = vi.fn(); const client = new OwnerConversation(request as OwnerRequest);
    await expect(client.send("reply", undefined, "invalid")).rejects.toThrow("failed request could not be selected");
    await expect(client.send("reply", "c".repeat(32), "e".repeat(32))).rejects.toThrow("failed request could not be selected");
    expect(request).not.toHaveBeenCalled();
  });

  it("rejects malformed question selection before making a request", async () => {
    const request = vi.fn();
    const client = new OwnerConversation(request as OwnerRequest);
    await expect(client.send("reply", "invalid")).rejects.toThrow("question could not be selected");
    expect(request).not.toHaveBeenCalled();
  });

  it("sends a new message without binding any previous question", async () => {
    const request = vi.fn(async (method: string) => method === "experimental_owner_status"
      ? { processing_ready: true } : { message_id: id });
    const client = new OwnerConversation(request as OwnerRequest);
    await client.send("A different topic");
    expect(request).toHaveBeenCalledWith("experimental_owner_ingress", { prompt: "A different topic" });
  });
  it("requires the exact pending question for a Work reply and handles a definitive stale rejection", async () => {
    const question = "Where should the guests park?";
    const target = "c".repeat(32);
    const revision = "a".repeat(64);
    const request = vi.fn(async (method: string) => {
      if (method === "experimental_owner_status") return { processing_ready: true };
      throw new Error("ValueError: owner_question_context_unavailable");
    });
    const client = new OwnerConversation(request as OwnerRequest);
    await expect(client.send("Street parking", target, undefined, undefined, undefined, { message: question, revision })).rejects.toThrow("Your draft was kept.");
    expect(request).toHaveBeenCalledWith("experimental_owner_ingress", {
      prompt: "Street parking", reply_to_message_id: target, require_pending_question: true, pending_question_text: question,
      pending_question_revision: revision,
    });
    expect(client.blockingState()).toBe("idle");
  });
  it("does not submit unless the daemon confirms a connected owner worker", async () => {
    const request = vi.fn(async () => ({ processing_ready: false }));
    const client = new OwnerConversation(request as OwnerRequest);
    await expect(client.send("hello")).rejects.toThrow("not ready");
    expect(request).toHaveBeenCalledTimes(1);
  });

  it("explains a legacy-claim conflict before submission", async () => {
    const request = vi.fn(async () => ({ owner_only: true, processing_ready: false, blocking_reason: "legacy_claim_conflict" }));
    const client = new OwnerConversation(request as OwnerRequest);
    await expect(client.send("hello")).rejects.toThrow("queued work or its saved state");
    expect(request).toHaveBeenCalledTimes(1);
    expect(ownerUnavailableMessage("queue_unavailable")).toContain("queue is unavailable");
    expect(ownerUnavailableMessage("future_unknown_reason")).toContain("not ready");
  });

  it("does not submit a second turn while the previous turn is unresolved", async () => {
    const request = vi.fn(async (method: string) => method === "experimental_owner_status" ? { processing_ready: true } : { message_id: id });
    const client = new OwnerConversation(request as OwnerRequest);
    await client.send("first");
    await expect(client.send("second")).rejects.toThrow("current conversation");
    expect(request.mock.calls.filter(([method]) => method === "experimental_owner_ingress")).toHaveLength(1);
  });

  it("does not automatically resubmit after an uncertain ingress response", async () => {
    const request = vi.fn(async (method: string) => {
      if (method === "experimental_owner_status") return { processing_ready: true };
      throw new Error("socket dropped");
    });
    const client = new OwnerConversation(request as OwnerRequest);
    await expect(client.send("hello")).rejects.toThrow("could not be confirmed");
    expect(client.blockingState()).toBe("uncertain");
    await expect(client.send("hello")).rejects.toThrow("Check the request in Conversation");
    expect(request.mock.calls.filter(([method]) => method === "experimental_owner_ingress")).toHaveLength(1);
  });

  it("submits and accepts one answer before acknowledging its exact token", async () => {
    const calls: string[] = [];
    const request = vi.fn(async (method: string, params?: Record<string, unknown>) => {
      calls.push(method);
      if (method === "experimental_owner_status") return params?.message_id ? { status: "ready" } : { processing_ready: true };
      if (method === "experimental_owner_ingress") return { message_id: id };
      if (method === "experimental_owner_take_draft") return { message_id: id, message: "answer", acknowledgement_token: token, delivery_status: "started_unconfirmed" };
      return { status: "client_acknowledged" };
    });
    const client = new OwnerConversation(request as OwnerRequest);
    const seen = vi.fn(() => calls.push("display"));
    await client.send("hello");
    await client.poll(seen);
    await client.poll(seen);
    expect(seen).toHaveBeenCalledExactlyOnceWith(id, "answer", "answer");
    expect(calls).toEqual(["experimental_owner_status", "experimental_owner_ingress", "experimental_owner_status", "experimental_owner_take_draft", "display", "experimental_owner_ack_draft"]);
    expect(request).toHaveBeenLastCalledWith("experimental_owner_ack_draft", { message_id: id, acknowledgement_token: token });
  });

  it("exposes a delivered clarification as a question", async () => {
    const request = vi.fn(async (method: string, params?: Record<string, unknown>) => {
      if (method === "experimental_owner_status") return params?.message_id ? { status: "ready" } : { processing_ready: true };
      if (method === "experimental_owner_ingress") return { message_id: id };
      if (method === "experimental_owner_take_draft") return { message_id: id, message: "Which one?", kind: "question", acknowledgement_token: token, delivery_status: "started_unconfirmed" };
      return { status: "client_acknowledged" };
    });
    const client = new OwnerConversation(request as OwnerRequest);
    const seen = vi.fn();
    await client.send("hello");
    await client.poll(seen);
    expect(seen).toHaveBeenCalledExactlyOnceWith(id, "Which one?", "question");
    expect(client.hasPending()).toBe(false);
  });

  it("passes verified cancellation uncertainty to the conversation", async () => {
    const effect = { kind: "scheduled_task_cancelled", schedule_id: "fixture", name: "Pantry", execution_may_have_started: true };
    const request = vi.fn(async (method: string, params?: Record<string, unknown>) => {
      if (method === "experimental_owner_status") return params?.message_id ? { status: "ready" } : { processing_ready: true };
      if (method === "experimental_owner_ingress") return { message_id: id };
      if (method === "experimental_owner_take_draft") return { message_id: id, message: "Listo.", committed_effect: effect, acknowledgement_token: token, delivery_status: "started_unconfirmed" };
      return { status: "client_acknowledged" };
    });
    const client = new OwnerConversation(request as OwnerRequest);
    const seen = vi.fn();
    await client.send("Cancel the check");
    await client.poll(seen);
    expect(seen).toHaveBeenCalledExactlyOnceWith(id, "Listo.", "answer", effect);
  });

  it.each([undefined, { bad: "surface" }])("acknowledges the private Gmail fallback when A2UI is absent or invalid", async (surface) => {
    const request = vi.fn(async (method: string) => {
      if (method === "experimental_owner_status") return { owner_only: true, processing_ready: true, status: "ready" };
      if (method === "experimental_owner_ingress") return { message_id: id };
      if (method === "experimental_owner_take_draft") return {
        message_id: id, message: "Private fallback", kind: "answer", private_gmail: true, private_a2ui: surface,
        acknowledgement_token: token, delivery_status: "started_unconfirmed",
      };
      return { status: "client_acknowledged" };
    });
    const conversation = new OwnerConversation(request as OwnerRequest);
    await conversation.send("Find the workshop message");
    const shown = vi.fn();
    await conversation.poll(shown);
    expect(shown).toHaveBeenCalledWith(id, "Private fallback", "answer", undefined, "gmail", undefined);
    expect(request).toHaveBeenLastCalledWith("experimental_owner_ack_draft", { message_id: id, acknowledgement_token: token });
  });

  it.each(["complete", "refresh_required"])("acknowledges the owner-only Outlook result with its %s status", async (outlookStatus) => {
    const result = { count: 0, observed_at: "2026-11-26T17:00:00Z", timezone: "America/Mexico_City", locale: "es-MX",
      independent_findings: { gmail: { status: "complete", count: 4, unit: "messages", observed_at: "2026-11-26T17:00:00Z" },
        settings: { status: "complete", integrations: [{ provider: "microsoft", count: 1 }] } } };
    const request = vi.fn(async (method: string) => {
      if (method === "experimental_owner_status") return { processing_ready: true, status: "ready" };
      if (method === "experimental_owner_ingress") return { message_id: id };
      if (method === "experimental_owner_take_draft") return {
        message_id: id, message: "Hotmail Inbox result", kind: "answer", outlook_inbox_status: outlookStatus,
        ...(outlookStatus === "complete" ? { outlook_inbox_result: result } : {}),
        acknowledgement_token: token, delivery_status: "started_unconfirmed",
      };
      return { status: "client_acknowledged" };
    });
    const conversation = new OwnerConversation(request as OwnerRequest);
    await conversation.send("Check my Hotmail Inbox");
    const shown = vi.fn();
    await conversation.poll(shown);
    expect(shown).toHaveBeenCalledExactlyOnceWith(id, "Hotmail Inbox result", "answer", undefined, "outlook", undefined,
      outlookStatus === "complete" ? { status: outlookStatus, result } : { status: outlookStatus });
    expect(request).toHaveBeenLastCalledWith("experimental_owner_ack_draft", { message_id: id, acknowledgement_token: token });
  });

  it("acknowledges a scoped Outlook question before exposing the findings and question", async () => {
    const question = "Which dates should I check in Google Calendar?";
    const result = { count: 9, observed_at: "2026-11-26T17:00:00Z", timezone: "UTC", question };
    let acknowledged = false;
    const request = vi.fn(async (method: string) => {
      if (method === "experimental_owner_status") return { processing_ready: true, status: "ready" };
      if (method === "experimental_owner_ingress") return { message_id: id };
      if (method === "experimental_owner_take_draft") return {
        message_id: id, message: question, kind: "question", status_question: true, outlook_inbox_status: "complete",
        outlook_inbox_result: result, acknowledgement_token: token, delivery_status: "started_unconfirmed",
      };
      acknowledged = true;
      return { status: "client_acknowledged" };
    });
    const conversation = new OwnerConversation(request as OwnerRequest);
    await conversation.send("Check my Outlook Inbox and ask which Calendar dates to use.");
    const shown = vi.fn(() => expect(acknowledged).toBe(true));
    await conversation.poll(shown);
    expect(shown).toHaveBeenCalledExactlyOnceWith(id, question, "question", undefined, "outlook", undefined,
      { status: "complete", result });
    expect(request).toHaveBeenLastCalledWith("experimental_owner_ack_draft", { message_id: id, acknowledgement_token: token });
  });

  it.each([{ count: -1 }, { count: 6, independent_findings: { settings: { status: "complete",
    integrations: [{ provider: "<unverified>", count: 1 }] } } }])(
    "rejects malformed Outlook counts or independent findings instead of displaying fallback prose", async (receipt) => {
    const request = vi.fn(async (method: string) => {
      if (method === "experimental_owner_status") return { processing_ready: true, status: "ready" };
      if (method === "experimental_owner_ingress") return { message_id: id };
      return { message_id: id, message: "999 unread", kind: "answer", outlook_inbox_status: "complete",
        outlook_inbox_result: { ...receipt, observed_at: "2026-11-26T17:00:00Z", timezone: "UTC" },
        acknowledgement_token: token, delivery_status: "started_unconfirmed" };
    });
    const conversation = new OwnerConversation(request as OwnerRequest);
    await conversation.send("Check my Hotmail Inbox");
    const shown = vi.fn();
    await expect(conversation.poll(shown)).rejects.toThrow("The answer could not be confirmed.");
    expect(shown).not.toHaveBeenCalled();
    expect(request.mock.calls.map(([method]) => method)).not.toContain("experimental_owner_ack_draft");
  });

  it("does not display or acknowledge an unknown pickup kind", async () => {
    const request = vi.fn(async (method: string, params?: Record<string, unknown>) => {
      if (method === "experimental_owner_status") return params?.message_id ? { status: "ready" } : { processing_ready: true };
      if (method === "experimental_owner_ingress") return { message_id: id };
      if (method === "experimental_owner_take_draft") return { message_id: id, message: "answer", kind: "other", acknowledgement_token: token, delivery_status: "started_unconfirmed" };
      return { status: "client_acknowledged" };
    });
    const client = new OwnerConversation(request as OwnerRequest);
    const seen = vi.fn();
    await client.send("hello");
    await expect(client.poll(seen)).rejects.toThrow("could not be confirmed");
    expect(seen).not.toHaveBeenCalled();
    expect(request.mock.calls.filter(([method]) => method === "experimental_owner_ack_draft")).toHaveLength(0);
  });

  it("never repeats a pickup whose response was lost", async () => {
    const request = vi.fn(async (method: string, params?: Record<string, unknown>) => {
      if (method === "experimental_owner_status") return params?.message_id ? { status: "ready" } : { processing_ready: true };
      if (method === "experimental_owner_ingress") return { message_id: id };
      throw new Error("socket dropped");
    });
    const client = new OwnerConversation(request as OwnerRequest);
    await client.send("hello");
    await expect(client.poll(() => {})).rejects.toThrow("not be fetched again automatically");
    await client.poll(() => {});
    expect(request.mock.calls.filter(([method]) => method === "experimental_owner_take_draft")).toHaveLength(1);
  });

  it("does not claim an unavailable result was never delivered", async () => {
    const request = vi.fn(async (method: string, params?: Record<string, unknown>) => {
      if (method === "experimental_owner_status") return params?.message_id ? { status: "unavailable" } : { processing_ready: true };
      if (method === "experimental_owner_ingress") return { message_id: id };
      throw new Error("unexpected request");
    });
    const client = new OwnerConversation(request as OwnerRequest);
    await client.send("hello");
    await expect(client.poll(() => {})).rejects.toThrow("unavailable or unconfirmed");
    expect(request.mock.calls.filter(([method]) => method === "experimental_owner_take_draft")).toHaveLength(0);
  });

  it("explains a known failure without retrying the request or fetching a draft", async () => {
    const request = vi.fn(async (method: string, params?: Record<string, unknown>) => {
      if (method === "experimental_owner_status") return params?.message_id
        ? { status: "failed", failure_code: "source_incomplete" } : { processing_ready: true };
      if (method === "experimental_owner_ingress") return { message_id: id };
      throw new Error("unexpected request");
    });
    const client = new OwnerConversation(request as OwnerRequest);
    await client.send("hello");
    await expect(client.poll(() => {})).rejects.toMatchObject({ messageId: id, failureCode: "source_incomplete", message: expect.stringContaining("source could not be verified as complete") });
    expect(request.mock.calls.filter(([method]) => method === "experimental_owner_take_draft")).toHaveLength(0);
    expect(client.hasPending()).toBe(false);
  });

  it("explains when a follow-up question cannot be checked", async () => {
    const request = vi.fn(async (method: string, params?: Record<string, unknown>) => {
      if (method === "experimental_owner_status") return params?.message_id
        ? { status: "failed", failure_code: "clarification_unverified" } : { processing_ready: true };
      if (method === "experimental_owner_ingress") return { message_id: id };
      throw new Error("unexpected request");
    });
    const client = new OwnerConversation(request as OwnerRequest);
    await client.send("hello");
    await expect(client.poll(() => {})).rejects.toThrow("follow-up question could not be checked");
    expect(request.mock.calls.filter(([method]) => method === "experimental_owner_take_draft")).toHaveLength(0);
  });

  it("distinguishes an unavailable clarification check", async () => {
    const request = vi.fn(async (method: string, params?: Record<string, unknown>) => {
      if (method === "experimental_owner_status") return params?.message_id
        ? { status: "failed", failure_code: "clarification_review_unavailable" } : { processing_ready: true };
      if (method === "experimental_owner_ingress") return { message_id: id };
      throw new Error("unexpected request");
    });
    const client = new OwnerConversation(request as OwnerRequest);
    await client.send("hello");
    await expect(client.poll(() => {})).rejects.toThrow("clarification check is unavailable");
    expect(request.mock.calls.filter(([method]) => method === "experimental_owner_take_draft")).toHaveLength(0);
  });

  it("never displays an unknown backend failure string", async () => {
    const secret = "raw private source or exception";
    const request = vi.fn(async (method: string, params?: Record<string, unknown>) => {
      if (method === "experimental_owner_status") return params?.message_id
        ? { status: "failed", failure_code: secret } : { processing_ready: true };
      if (method === "experimental_owner_ingress") return { message_id: id };
      throw new Error("unexpected request");
    });
    const client = new OwnerConversation(request as OwnerRequest);
    await client.send("hello");
    await expect(client.poll(() => {})).rejects.toThrow("result may be unavailable or unconfirmed");
  });

  it("does not start the same pickup twice when poll cycles overlap", async () => {
    let finishStatus!: (value: { status: string }) => void;
    const waiting = new Promise<{ status: string }>((resolve) => { finishStatus = resolve; });
    const request = vi.fn(async (method: string, params?: Record<string, unknown>) => {
      if (method === "experimental_owner_status") return params?.message_id ? waiting : { processing_ready: true };
      if (method === "experimental_owner_ingress") return { message_id: id };
      if (method === "experimental_owner_take_draft") return { message_id: id, message: "answer", acknowledgement_token: token, delivery_status: "started_unconfirmed" };
      return { status: "client_acknowledged" };
    });
    const client = new OwnerConversation(request as OwnerRequest);
    const seen = vi.fn();
    await client.send("hello");
    const first = client.poll(seen);
    const second = client.poll(seen);
    finishStatus({ status: "ready" });
    await Promise.all([first, second]);
    expect(request.mock.calls.filter(([method]) => method === "experimental_owner_take_draft")).toHaveLength(1);
    expect(seen).toHaveBeenCalledTimes(1);
  });

  it("does not pick up an answer after the owner stopped that request", async () => {
    let finishStatus!: (value: { status: string }) => void;
    const waiting = new Promise<{ status: string }>((resolve) => { finishStatus = resolve; });
    const request = vi.fn(async (method: string, params?: Record<string, unknown>) => {
      if (method === "experimental_owner_status") return params?.message_id ? waiting : { processing_ready: true };
      if (method === "experimental_owner_ingress") return { message_id: id };
      throw new Error("unexpected pickup");
    });
    const client = new OwnerConversation(request as OwnerRequest);
    await client.send("hello");
    const poll = client.poll(() => {});
    client.forgetAbandoned(id);
    finishStatus({ status: "ready" });
    await poll;
    expect(request.mock.calls.filter(([method]) => method === "experimental_owner_take_draft")).toHaveLength(0);
  });

  it("opens a listed ready answer only after an explicit adoption following reload", async () => {
    const request = vi.fn(async (method: string) => {
      if (method === "experimental_owner_status") return { status: "ready" };
      if (method === "experimental_owner_take_draft") return { message_id: id, message: "answer", acknowledgement_token: token, delivery_status: "started_unconfirmed" };
      return { status: "client_acknowledged" };
    });
    const client = new OwnerConversation(request as OwnerRequest);
    const seen = vi.fn();
    await client.poll(seen);
    expect(request).not.toHaveBeenCalled();
    client.adoptReady(id);
    await client.poll(seen);
    expect(seen).toHaveBeenCalledExactlyOnceWith(id, "answer", "answer");
    expect(client.hasPending()).toBe(false);
  });

  it("reconciles a lost ack response from durable status without repeating pickup", async () => {
    let ackAttempted = false;
    const request = vi.fn(async (method: string, params?: Record<string, unknown>) => {
      if (method === "experimental_owner_status") return params?.message_id ? { status: ackAttempted ? "client_acknowledged" : "ready" } : { processing_ready: true };
      if (method === "experimental_owner_ingress") return { message_id: id };
      if (method === "experimental_owner_take_draft") return { message_id: id, message: "answer", acknowledgement_token: token, delivery_status: "started_unconfirmed" };
      ackAttempted = true;
      throw new Error("socket dropped");
    });
    const client = new OwnerConversation(request as OwnerRequest);
    const seen = vi.fn();
    await client.send("hello");
    await expect(client.poll(seen)).rejects.toThrow("saving it to conversation history could not be confirmed");
    expect(await client.poll(seen)).toBe(true);
    expect(seen).toHaveBeenCalledTimes(1);
    expect(client.hasPending()).toBe(false);
    expect(request.mock.calls.filter(([method]) => method === "experimental_owner_ack_draft")).toHaveLength(1);
  });

  it("retries only the same ack token after a daemon restart loses status", async () => {
    let ackAttempts = 0;
    const request = vi.fn(async (method: string, params?: Record<string, unknown>) => {
      if (method === "experimental_owner_status") return params?.message_id ? { status: ackAttempts ? "unavailable" : "ready" } : { processing_ready: true };
      if (method === "experimental_owner_ingress") return { message_id: id };
      if (method === "experimental_owner_take_draft") return { message_id: id, message: "answer", acknowledgement_token: token, delivery_status: "started_unconfirmed" };
      if (++ackAttempts === 1) throw new Error("ack response lost");
      return { status: "client_acknowledged" };
    });
    const client = new OwnerConversation(request as OwnerRequest);
    const seen = vi.fn();
    await client.send("hello");
    await expect(client.poll(seen)).rejects.toThrow("could not be confirmed");
    expect(client.hasPending()).toBe(true);
    expect(client.isWorking()).toBe(false);
    await expect(client.poll(seen)).resolves.toBe(true);
    expect(client.hasPending()).toBe(false);
    expect(seen).toHaveBeenCalledTimes(1);
    expect(request.mock.calls.filter(([method]) => method === "experimental_owner_take_draft")).toHaveLength(1);
    expect(request.mock.calls.filter(([method]) => method === "experimental_owner_ack_draft")).toEqual([
      ["experimental_owner_ack_draft", { message_id: id, acknowledgement_token: token }],
      ["experimental_owner_ack_draft", { message_id: id, acknowledgement_token: token }],
    ]);
  });

  it("keeps an unconfirmed answer when the restarted daemon rejects its token", async () => {
    let ackAttempts = 0;
    const request = vi.fn(async (method: string, params?: Record<string, unknown>) => {
      if (method === "experimental_owner_status") return params?.message_id ? { status: ackAttempts ? "unavailable" : "ready" } : { processing_ready: true };
      if (method === "experimental_owner_ingress") return { message_id: id };
      if (method === "experimental_owner_take_draft") return { message_id: id, message: "answer", acknowledgement_token: token, delivery_status: "started_unconfirmed" };
      ackAttempts++;
      throw new Error("acknowledgment unavailable");
    });
    const client = new OwnerConversation(request as OwnerRequest);
    const seen = vi.fn();
    await client.send("hello");
    await expect(client.poll(seen)).rejects.toThrow("could not be confirmed");
    await expect(client.poll(seen)).rejects.toThrow("could not be confirmed");
    await expect(client.poll(seen)).rejects.toThrow("could not be confirmed");
    expect(client.hasPending()).toBe(true);
    expect(ackAttempts).toBe(2);
    expect(seen).toHaveBeenCalledTimes(1);
    expect(request.mock.calls.filter(([method]) => method === "experimental_owner_take_draft")).toHaveLength(1);
  });

  it("does not treat a malformed acknowledgment response as success", async () => {
    const request = vi.fn(async (method: string, params?: Record<string, unknown>) => {
      if (method === "experimental_owner_status") return params?.message_id ? { status: "ready" } : { processing_ready: true };
      if (method === "experimental_owner_ingress") return { message_id: id };
      if (method === "experimental_owner_take_draft") return { message_id: id, message: "answer", acknowledgement_token: token, delivery_status: "started_unconfirmed" };
      return { status: "unexpected" };
    });
    const client = new OwnerConversation(request as OwnerRequest);
    await client.send("hello");
    await expect(client.poll(() => {})).rejects.toThrow("could not be confirmed");
    expect(client.hasPending()).toBe(true);
  });

  it("retries only the same exact token if an ack was not committed", async () => {
    let ackAttempts = 0;
    const request = vi.fn(async (method: string, params?: Record<string, unknown>) => {
      if (method === "experimental_owner_status") return params?.message_id ? { status: ackAttempts ? "started_unconfirmed" : "ready" } : { processing_ready: true };
      if (method === "experimental_owner_ingress") return { message_id: id };
      if (method === "experimental_owner_take_draft") return { message_id: id, message: "answer", acknowledgement_token: token, delivery_status: "started_unconfirmed" };
      if (++ackAttempts === 1) throw new Error("socket dropped");
      return { status: "client_acknowledged" };
    });
    const client = new OwnerConversation(request as OwnerRequest);
    const seen = vi.fn();
    await client.send("hello");
    await expect(client.poll(seen)).rejects.toThrow("could not be confirmed");
    expect(await client.poll(seen)).toBe(true);
    const acks = request.mock.calls.filter(([method]) => method === "experimental_owner_ack_draft");
    expect(acks).toHaveLength(2);
    expect(acks[0][1]).toEqual(acks[1][1]);
    expect(seen).toHaveBeenCalledTimes(1);
    expect(request.mock.calls.filter(([method]) => method === "experimental_owner_take_draft")).toHaveLength(1);
  });

  it("does not endlessly retry an acknowledgment that keeps failing", async () => {
    let ackAttempts = 0;
    const request = vi.fn(async (method: string, params?: Record<string, unknown>) => {
      if (method === "experimental_owner_status") return params?.message_id ? { status: ackAttempts ? "started_unconfirmed" : "ready" } : { processing_ready: true };
      if (method === "experimental_owner_ingress") return { message_id: id };
      if (method === "experimental_owner_take_draft") return { message_id: id, message: "answer", acknowledgement_token: token, delivery_status: "started_unconfirmed" };
      ++ackAttempts;
      throw new Error("socket dropped");
    });
    const client = new OwnerConversation(request as OwnerRequest);
    await client.send("hello");
    await expect(client.poll(() => {})).rejects.toThrow("could not be confirmed");
    await expect(client.poll(() => {})).rejects.toThrow("could not be confirmed");
    await expect(client.poll(() => {})).rejects.toThrow("could not be confirmed");
    expect(ackAttempts).toBe(2);
  });
});

it("distinguishes active work from a visible answer whose acknowledgement failed", async () => {
  const request = vi.fn(async (method: string, params?: Record<string, unknown>) => {
    if (method === "experimental_owner_status") return params?.message_id ? { status: "ready" } : { processing_ready: true };
    if (method === "experimental_owner_ingress") return { message_id: id };
    if (method === "experimental_owner_take_draft") return { message_id: id, message: "answer", acknowledgement_token: token, delivery_status: "started_unconfirmed" };
    throw new Error("ack response lost");
  });
  const client = new OwnerConversation(request as OwnerRequest);
  await client.send("first");
  expect(client.blockingState()).toBe("working");
  const seen = vi.fn();
  await expect(client.poll(seen)).rejects.toThrow("saving it to conversation history");
  expect(seen).toHaveBeenCalledOnce();
  expect(client.blockingState()).toBe("acknowledgement");
  await expect(client.send("second")).rejects.toThrow("Desktop received the answer");
  expect(request.mock.calls.filter(([method]) => method === "experimental_owner_ingress")).toHaveLength(1);
});

it("retries only the retained acknowledgement token on explicit recovery", async () => {
  let failAck = true;
  const request = vi.fn(async (method: string, params?: Record<string, unknown>) => {
    if (method === "experimental_owner_status") return params?.message_id ? { status: "ready" } : { processing_ready: true };
    if (method === "experimental_owner_ingress") return { message_id: id };
    if (method === "experimental_owner_take_draft") return { message_id: id, message: "answer", acknowledgement_token: token, delivery_status: "started_unconfirmed" };
    if (failAck) throw new Error("lost acknowledgement");
    return { status: "client_acknowledged" };
  });
  const client = new OwnerConversation(request as OwnerRequest);
  await client.send("first");
  await expect(client.poll(() => {})).rejects.toThrow("saving it to conversation history");
  failAck = false;
  expect(await client.retryAcknowledgement()).toBe(true);
  expect(client.blockingState()).toBe("idle");
  expect(request.mock.calls.filter(([method]) => method === "experimental_owner_take_draft")).toHaveLength(1);
  expect(request.mock.calls.filter(([method]) => method === "experimental_owner_ack_draft")).toEqual([
    ["experimental_owner_ack_draft", { message_id: id, acknowledgement_token: token }],
    ["experimental_owner_ack_draft", { message_id: id, acknowledgement_token: token }],
  ]);
});

it("does not claim recovery when acknowledgement is in flight or pickup lacks a token", async () => {
  let finish!: (value: {status: string}) => void;
  const waiting = new Promise<{status: string}>((resolve) => { finish = resolve; });
  const request = vi.fn(async (method: string, params?: Record<string, unknown>) => {
    if (method === "experimental_owner_status") return params?.message_id ? { status: "ready" } : { processing_ready: true };
    if (method === "experimental_owner_ingress") return { message_id: id };
    if (method === "experimental_owner_take_draft") return { message_id: id, message: "answer", acknowledgement_token: token, delivery_status: "started_unconfirmed" };
    return waiting;
  });
  const client = new OwnerConversation(request as OwnerRequest);
  await client.send("first");
  expect(await client.retryAcknowledgement()).toBe(false);
  const polling = client.poll(() => {});
  await vi.waitFor(() => expect(request.mock.calls.some(([method]) => method === "experimental_owner_ack_draft")).toBe(true));
  expect(await client.retryAcknowledgement()).toBe(false);
  finish({status: "client_acknowledged"});
  await polling;
  expect(client.hasPending()).toBe(false);
});

it("adopts only a released answer that is ready and never adopts uncertain delivery", async () => {
  let state = "started_unconfirmed";
  const request = vi.fn(async (method: string) => {
    if (method === "experimental_owner_status") return {status: state};
    if (method === "experimental_owner_take_draft") return {message_id: id, message: "follow-up answer", acknowledgement_token: token, delivery_status: "started_unconfirmed"};
    return {status: "client_acknowledged"};
  });
  const client = new OwnerConversation(request as OwnerRequest);
  expect(await client.adoptReleased(id)).toBe(false);
  expect(client.hasPending()).toBe(false);
  state = "ready";
  expect(await client.adoptReleased(id)).toBe(true);
  const seen = vi.fn();
  await client.poll(seen);
  expect(seen).toHaveBeenCalledExactlyOnceWith(id, "follow-up answer", "answer");
  expect(client.hasPending()).toBe(false);
  expect(request.mock.calls.filter(([method]) => method === "experimental_owner_take_draft")).toHaveLength(1);
});

it("uses the supplied stable id for follow-up submissions and reports a late race", async () => {
  const request = vi.fn(async () => ({ id: token, status: "late" }));
  const client = new OwnerConversation(request as OwnerRequest);
  expect(await client.queueFollowup("Add apples", id, token)).toBe("late");
  expect(request).toHaveBeenCalledExactlyOnceWith("experimental_owner_followup_add", {
    active_message_id: id, prompt: "Add apples", request_id: token,
  });
});

it("delivers the device-state check with the original answer and acknowledges it once", async () => {
  const request = vi.fn(async (method: string, params?: Record<string, unknown>) => {
    if (method === "experimental_owner_status") return params?.message_id ? { status: "ready" } : { processing_ready: true };
    if (method === "experimental_owner_ingress") return { message_id: id };
    if (method === "experimental_owner_take_draft") return { message_id: id, message: "The effect is unconfirmed.",
      kind: "answer", acknowledgement_token: token, delivery_status: "started_unconfirmed", action_recovery: "check_device_state" };
    return { status: "client_acknowledged" };
  });
  const client = new OwnerConversation(request as OwnerRequest);
  const seen = vi.fn();
  await client.send("Turn on the fixture device.");
  await client.poll(seen);
  await client.poll(seen);
  expect(seen.mock.calls.map((args) => [args[0], args[8]])).toEqual([[id, "check_device_state"]]);
  expect(request.mock.calls.filter(([method]) => method === "experimental_owner_ack_draft")).toHaveLength(1);
});


it("keeps a rejected stale question as a draft edit and does not mark the send uncertain", async () => {
  const request = vi.fn(async (method: string, params?: Record<string, unknown>) => {
    if (method === "experimental_owner_status") return { processing_ready: true };
    if (method === "experimental_owner_ingress" && params?.reply_to_message_id)
      throw new Error("ValueError: owner_question_context_unavailable");
    if (method === "experimental_owner_ingress") return { message_id: id };
    throw new Error("unexpected request");
  });
  const client = new OwnerConversation(request as OwnerRequest);
  await expect(client.send("Tomorrow at nine", "b".repeat(32))).rejects.toThrow("You can no longer reply to this question");
  expect(client.hasPending()).toBe(false);
  expect(client.blockingState()).toBe("idle");
  expect(request.mock.calls.filter(([method]) => method === "experimental_owner_ingress")).toHaveLength(1);
});

it("keeps a private reply hidden when the ACK transport is lost and checks its exact token once", async () => {
  let attempts = 0;
  const request = vi.fn(async (method: string, params?: Record<string, unknown>) => {
    if (method === "experimental_owner_status") return params?.message_id
      ? { status: attempts ? "started_unconfirmed" : "ready" } : { processing_ready: true };
    if (method === "experimental_owner_ingress") return { message_id: id };
    if (method === "experimental_owner_take_draft") return { message_id: id, kind: "answer",
      message: "Private calendar reply", private_calendar: true, acknowledgement_token: token,
      delivery_status: "started_unconfirmed" };
    if (++attempts === 1) throw new Error("socket dropped");
    return { status: "client_acknowledged" };
  });
  const client = new OwnerConversation(request as OwnerRequest);
  const shown = vi.fn();
  await client.send("Check my calendar");
  await expect(client.poll(shown)).rejects.toThrow("The private reply could not be confirmed.");
  expect(shown).not.toHaveBeenCalled();
  expect(client.hasPending()).toBe(true);
  expect(await client.poll(shown)).toBe(true);
  expect(shown).not.toHaveBeenCalled();
  expect(client.hasPending()).toBe(false);
  expect(request.mock.calls.filter(([method]) => method === "experimental_owner_take_draft")).toHaveLength(1);
  expect(request.mock.calls.filter(([method]) => method === "experimental_owner_ack_draft")).toEqual([
    ["experimental_owner_ack_draft", { message_id: id, acknowledgement_token: token }],
    ["experimental_owner_ack_draft", { message_id: id, acknowledgement_token: token }],
  ]);
});

it("rejects a mixed attachment and reply before contacting the daemon", async () => {
  const request = vi.fn();
  const owner = new OwnerConversation(request);
  await expect(owner.send("", id, undefined, undefined, undefined, undefined, [
    { name: "invoice.txt", mime_type: "text/plain", kind: "file", data_base64: "YQ==" },
  ])).rejects.toThrow("new message");
  expect(request).not.toHaveBeenCalled();
  expect(ownerFailureMessage("media_unavailable")).toMatch(/attachments.+history.+compatible model/);
});

it("waits for a live audience before starting pickup and stops checking after the receipt", async () => {
  const request = vi.fn(async (method: string) => {
    if (method === "experimental_owner_status") return { status: "ready" };
    if (method === "experimental_owner_take_draft") return {
      message_id: id, message: "answer", acknowledgement_token: token, delivery_status: "started_unconfirmed",
    };
    if (method === "experimental_owner_ack_draft") return { status: "client_acknowledged" };
    throw new Error(method);
  });
  const client = new OwnerConversation(request as OwnerRequest);
  client.adoptReady(id);
  const display = vi.fn();
  let focused = true;
  const status = client.poll(display, { canPickUp: () => focused });
  focused = false;
  await status;
  expect(client.needsStatusCheck()).toBe(true);
  expect(request.mock.calls).toHaveLength(1);
  expect(display).not.toHaveBeenCalled();
  await client.poll(display, { canPickUp: () => true });
  expect(display).toHaveBeenCalledTimes(1);
  expect(client.needsStatusCheck()).toBe(false);
  expect(request.mock.calls.map(call => call[0])).toEqual(["experimental_owner_status", "experimental_owner_status",
    "experimental_owner_take_draft", "experimental_owner_ack_draft"]);
});
