import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { OwnerRecovery } from "./OwnerRecoveryPanel";
import { abandonOwnerRequest, listOwnerRecovery, stopOwnerReadback, triageOwnerRecovery } from "./ownerRecovery";
import type { OwnerRequest } from "./ownerConversation";

const id = "a".repeat(32);

describe("owner request recovery", () => {
  it("keeps an uncertain scheduled send visible and dismissible without enabling replay or stop", async () => {
    const schedule = "scheduled_task_abcde01234567890";
    const due = "2026-12-24T16:25:20+00:00";
    const item = { message_id: schedule, channel: "telegram", prompt: "Check again", reminder_due_at: due,
      status: "telegram_delivery_unconfirmed", can_abandon: false, can_dismiss: true };
    const request = vi.fn().mockResolvedValueOnce({ items: [item] })
      .mockResolvedValueOnce({ message_ids: [schedule], dismissed: true });
    const items = await listOwnerRecovery(request as OwnerRequest);
    const html = renderToStaticMarkup(<OwnerRecovery items={items} timezone="America/Mexico_City"
      stopping="" onStop={() => {}} onShow={() => {}} />);
    expect(html).toContain("10:25");
    expect(html).toContain("backup alarm");
    expect(html).not.toContain("Stop request");
    await triageOwnerRecovery(request as OwnerRequest, [schedule], { dismissed: true, expectedStatuses: { [schedule]: item.status } });
    await expect(abandonOwnerRequest(request as OwnerRequest, schedule)).rejects.toThrow();
    await expect(stopOwnerReadback(request as OwnerRequest, schedule)).rejects.toThrow();
    expect(request).toHaveBeenCalledTimes(2);
    for (const change of [{ channel: "desktop" }, { status: "ready" }, { reminder_due_at: "12:34" }, { can_abandon: true }]) {
      request.mockResolvedValueOnce({ items: [{ ...item, ...change }] });
      await expect(listOwnerRecovery(request as OwnerRequest)).rejects.toThrow();
    }
  });

  it("lists server-owned requests without taking or stopping anything", async () => {
    const items = [{ message_id: id, prompt: "Find my note", status: "started_unconfirmed", can_abandon: true }];
    const request = vi.fn(async () => ({ items }));
    expect(await listOwnerRecovery(request as OwnerRequest)).toEqual(items);
    expect(request).toHaveBeenCalledOnce();
    expect(request).toHaveBeenCalledWith("experimental_owner_recovery_list", { include_triage: true });
  });

  it("keeps recovery available with older daemons that reject the triage option", async () => {
    const items = [{ message_id: id, prompt: "Find my note", status: "started_unconfirmed", can_abandon: false }];
    const request = vi.fn().mockRejectedValueOnce(new Error("ValueError: owner_recovery_payload_denied")).mockResolvedValueOnce({ items });
    expect(await listOwnerRecovery(request as OwnerRequest)).toEqual(items);
    expect(request).toHaveBeenNthCalledWith(2, "experimental_owner_recovery_list", {});
  });

  it("requires a receipt for the exact selected requests and desired state", async () => {
    const other = "b".repeat(32);
    const request = vi.fn().mockResolvedValueOnce({ message_ids: [other, id], dismissed: true })
      .mockResolvedValueOnce({ message_ids: [id, id], dismissed: false });
    const expectedStatuses = { [id]: "telegram_delivery_unconfirmed", [other]: "action_unconfirmed" };
    await expect(triageOwnerRecovery(request as OwnerRequest, [id, other], { dismissed: true, expectedStatuses })).resolves.toBeUndefined();
    expect(request).toHaveBeenCalledWith("experimental_owner_recovery_triage", {
      message_ids: [id, other], dismissed: true, expected_statuses: expectedStatuses,
    });
    await expect(triageOwnerRecovery(request as OwnerRequest, [id, other], { dismissed: false })).rejects.toThrow("could not be updated");
    expect(request).toHaveBeenLastCalledWith("experimental_owner_recovery_triage", { message_ids: [id, other], dismissed: false });
    await expect(triageOwnerRecovery(request as OwnerRequest, [id], { dismissed: true, expectedStatuses })).rejects.toThrow("could not be updated");
    expect(request).toHaveBeenCalledTimes(2);
  });

  it("requires an explicit stop action and carries no claim or token from the client", async () => {
    const request = vi.fn(async () => ({ status: "abandoned", delivery_status: "unconfirmed" }));
    expect(await abandonOwnerRequest(request as OwnerRequest, id)).toBe("unconfirmed");
    expect(request).toHaveBeenCalledExactlyOnceWith("experimental_owner_abandon", { message_id: id });
    await expect(abandonOwnerRequest(request as OwnerRequest, "wrong")).rejects.toThrow();
    expect(request).toHaveBeenCalledOnce();
  });

  it("stops only a confirmed active readback via its distinct action", async () => {
    const item = { message_id: id, prompt: "Check an interrupted result", status: "pending", can_abandon: false, can_cancel_active: true };
    const list = vi.fn(async () => ({ items: [item] }));
    expect(await listOwnerRecovery(list as OwnerRequest)).toEqual([item]);
    const malformed = vi.fn(async () => ({ items: [{ ...item, status: "action_unconfirmed" }] }));
    await expect(listOwnerRecovery(malformed as OwnerRequest)).rejects.toThrow("could not be checked");
    const request = vi.fn(async () => ({ status: "cancel_requested" }));
    await stopOwnerReadback(request as OwnerRequest, id);
    expect(request).toHaveBeenCalledExactlyOnceWith("experimental_owner_stop_readback", { message_id: id });
    const html = renderToStaticMarkup(<OwnerRecovery items={[item]} stopping="" onStop={() => {}} onShow={() => {}} />);
    expect(html).toContain("Checking the earlier action");
    expect(html).toContain("continue the conversation");
    expect(html).toContain("Stop check");
    expect(html).not.toContain("Show answer");
  });

  it("explains uncertainty when the daemon has not offered a stop", () => {
    const html = renderToStaticMarkup(<OwnerRecovery items={[
      { message_id: id, prompt: "Find my note", status: "pending", can_abandon: false },
    ]} stopping="" onStop={() => {}} onShow={() => {}} />);
    expect(html).toContain("not retry them automatically");
    expect(html).not.toContain("Stop request");
    expect(html).toContain("Find my note");
  });

  it("keeps past failures and expired approvals in history without asking for another decision", () => {
    const html = renderToStaticMarkup(<OwnerRecovery items={[
      { message_id: id, prompt: "Review delivery", status: "failed", can_abandon: false },
      { message_id: "2".repeat(32), prompt: "Check another route", status: "continuation_expired", can_abandon: false },
    ]} stopping="" onStop={() => {}} onShow={() => {}} />);
    expect(html).toContain("Other earlier requests (2)");
    expect(html).toContain("Request failed");
    expect(html).toContain("Earlier activity is still in history");
    expect(html).not.toMatch(/needs attention|needs review|Stop request/);
  });

  it("offers an explicit show action for a listed ready answer", () => {
    const html = renderToStaticMarkup(<OwnerRecovery items={[
      { message_id: id, prompt: "Find my note", status: "ready", can_abandon: false },
    ]} stopping="" onStop={() => {}} onShow={() => {}} />);
    expect(html).toContain("Show answer");
    expect(html).toContain("An answer is ready");
  });

  it("does not offer a stale ready answer after its claim expired", () => {
    const html = renderToStaticMarkup(<OwnerRecovery items={[
      { message_id: id, prompt: "Find my note", status: "ready", can_abandon: true },
    ]} stopping="" onStop={() => {}} onShow={() => {}} />);
    expect(html).toContain("request expired");
    expect(html).not.toContain("Show answer");
  });

  it("shows an unresolved action without offering replay or stop", () => {
    const html = renderToStaticMarkup(<OwnerRecovery items={[
      { message_id: id, prompt: "Synthetic request", status: "action_unconfirmed", can_abandon: false },
    ]} stopping="" onStop={() => {}} onShow={() => {}} />);
    expect(html).toContain("An action may have happened; its result is unknown");
    expect(html).toContain("Check the relevant device or service before trying again");
    expect(html).not.toContain("Show answer");
    expect(html).not.toContain("Stop request");
  });

  it("distinguishes unconfirmed Telegram sends from accepted replies needing reconciliation", () => {
    const html = renderToStaticMarkup(<OwnerRecovery items={[
      { message_id: id, prompt: "Telegram response", status: "telegram_delivery_unconfirmed", can_abandon: false },
      { message_id: "b".repeat(32), prompt: "Telegram response", status: "telegram_reconciliation_required", can_abandon: false },
      { message_id: "c".repeat(32), prompt: "Telegram request", status: "telegram_reply_unavailable", can_abandon: false },
    ]} stopping="" onStop={() => {}} onShow={() => {}} />);
    expect(html).toContain("Telegram delivery is unconfirmed");
    expect(html).toContain("Telegram accepted the response; saving its history is unconfirmed");
    expect(html).toContain("No Telegram reply was recorded");
    expect(html).toContain("will not be sent again automatically");
    expect(html).not.toContain("Show answer");
  });

  it("shows a committed cancellation and possible earlier execution", () => {
    const html = renderToStaticMarkup(<OwnerRecovery items={[{
      message_id: id, prompt: "Cancel the check", status: "effect_committed", can_abandon: false,
      committed_effect: { kind: "scheduled_task_cancelled", schedule_id: "fixture", name: "Pantry", execution_may_have_started: true },
    }]} stopping="" onStop={() => {}} onShow={() => {}} />);
    expect(html).toContain("scheduled task was cancelled");
    expect(html).toContain("may already have started");
    expect(html).not.toContain("Stop request");
  });

  it("rejects malformed discovery results instead of offering a stop", async () => {
    const request = vi.fn(async () => ({ items: [{ message_id: id, prompt: "x", status: "pending", can_abandon: "yes" }] }));
    await expect(listOwnerRecovery(request as OwnerRequest)).rejects.toThrow("could not be checked");
  });

  it("requires the daemon's wake-up instant and condition for deferred entries", async () => {
    const item = { message_id: id, prompt: "Check the reference", status: "deferred", can_abandon: true,
      resume_at: "2026-12-03T10:00:00-06:00", condition: "The reference is available" };
    const valid = vi.fn(async () => ({ items: [item] }));
    expect(await listOwnerRecovery(valid as OwnerRequest)).toEqual([item]);
    const missingOffset = vi.fn(async () => ({ items: [{ ...item, resume_at: "2026-12-03T10:00:00" }] }));
    await expect(listOwnerRecovery(missingOffset as OwnerRequest)).rejects.toThrow("could not be checked");
  });
});
