// @vitest-environment jsdom
import { act } from "react";
import { createRoot } from "react-dom/client";
import { expect, it, vi } from "vitest";
import { OwnerRecovery, OwnerRequestRecovery } from "./OwnerRecoveryPanel";

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
const id = "a".repeat(32);
it.each([false, true])("keeps focus after a contextual stop receipt (focus moved: %s)", async (focusMoved) => {
  const element = document.body.appendChild(document.createElement("div"));
  const other = document.body.appendChild(document.createElement("button"));
  const root = createRoot(element);
  const stop = vi.fn();
  const item = { message_id: id, prompt: "Check the reference", status: "pending", can_abandon: true };
  const render = (stopping = "", notice?: string) => <OwnerRequestRecovery item={notice ? undefined : item}
    actionsEnabled stopping={stopping} notice={notice} timezone="UTC" onShow={() => {}} onStop={stop} />;
  try {
    await act(async () => root.render(render()));
    element.querySelector("details")!.open = true;
    await act(async () => element.querySelector<HTMLButtonElement>('button[aria-label^="Stop request"]')!.click());
    const confirm = element.querySelector<HTMLButtonElement>('button[aria-label^="Confirm stop request"]')!;
    confirm.focus();
    await act(async () => { confirm.click(); root.render(render(id)); });
    expect(stop).toHaveBeenCalledExactlyOnceWith(id);
    if (focusMoved) other.focus();
    await act(async () => root.render(render("", "Request stopped.")));
    const receipt = element.querySelector('[role="status"]');
    expect(receipt?.textContent).toBe("Request stopped.");
    expect(document.activeElement).toBe(focusMoved ? other : receipt);
  } finally {
    await act(async () => root.unmount());
    element.remove();
    other.remove();
  }
});

async function openEarlierRequests(element: HTMLElement) {
  const details = [...element.querySelectorAll("details")].find(item => item.querySelector("summary")?.textContent?.startsWith("Other earlier requests"));
  expect(details?.open).toBe(false);
  await act(async () => { details!.open = true; });
}

it("shows a deferred request and uses the existing stop confirmation", async () => {
  const element = document.createElement("div"), root = createRoot(element), stop = vi.fn(), show = vi.fn();
  const item = { message_id: id, prompt: "Check the reference", status: "deferred", can_abandon: true,
    resume_at: "2026-12-03T10:00:00-06:00", condition: "The reference is available" };
  await act(async () => root.render(<OwnerRecovery items={[item]} stopping="" onStop={stop} onShow={show} />));
  expect(element.textContent).toContain("Waiting until the next check");
  expect(element.textContent).toContain(item.condition);
  expect(element.querySelector("time")?.dateTime).toBe(item.resume_at);
  expect(element.querySelector("details")).toBeNull();
  expect(element.querySelector('button[aria-label^="Show answer"]')).toBeNull();
  await act(async () => element.querySelector<HTMLButtonElement>('button[aria-label^="Stop request"]')!.click());
  expect(stop).not.toHaveBeenCalled();
  await act(async () => element.querySelector<HTMLButtonElement>('div[role="group"] button[aria-label^="Stop request"]')!.click());
  expect(stop).toHaveBeenCalledExactlyOnceWith(id);
  expect(show).not.toHaveBeenCalled();
  await act(async () => root.unmount());
});

it("confirms stopping the specific eligible request and allows keeping it", async () => {
  const element = document.createElement("div"), root = createRoot(element), stop = vi.fn();
  const item = { message_id: id, prompt: "A prior request", status: "unavailable", can_abandon: true };
  await act(async () => root.render(<OwnerRecovery items={[item]} stopping="" onStop={stop} onShow={() => {}} />));
  await openEarlierRequests(element);
  expect(element.querySelector(`#owner-recovery-${id}`)).not.toBeNull();
  await act(async () => element.querySelector<HTMLButtonElement>('button[aria-label="Stop request 1: A prior request"]')!.click());
  expect(stop).not.toHaveBeenCalled();
  expect(element.textContent).toContain("anything that may already have happened is not undone");
  await act(async () => element.querySelector<HTMLButtonElement>('button[aria-label="Keep request 1: A prior request"]')!.click());
  expect(stop).not.toHaveBeenCalled();
  await act(async () => element.querySelector<HTMLButtonElement>('button[aria-label="Stop request 1: A prior request"]')!.click());
  await act(async () => element.querySelector<HTMLButtonElement>('button[aria-label="Confirm stop request 1: A prior request"]')!.click());
  expect(stop).toHaveBeenCalledExactlyOnceWith(id);
  await act(async () => root.unmount());
});
it("withdraws the stop confirmation if eligibility changes", async () => {
  const element = document.createElement("div"), root = createRoot(element), stop = vi.fn();
  const render = (can_abandon: boolean) => <OwnerRecovery items={[{ message_id: id, prompt: "A prior request", status: "unavailable", can_abandon }]} stopping="" onStop={stop} onShow={() => {}} />;
  await act(async () => root.render(render(true)));
  await openEarlierRequests(element);
  await act(async () => element.querySelector<HTMLButtonElement>("button")!.click());
  await act(async () => root.render(render(false)));
  expect(element.textContent).toContain("Result unavailable");
  expect(element.querySelector("button")).toBeNull();
  expect(stop).not.toHaveBeenCalled();
  await act(async () => root.unmount());
});

it("distinguishes actions for requests with identical excerpts", async () => {
  const element = document.createElement("div"), root = createRoot(element), stop = vi.fn();
  const items = ["a", "b"].map(value => ({ message_id: value.repeat(32), prompt: "The same request", status: "unavailable", can_abandon: true }));
  await act(async () => root.render(<OwnerRecovery items={items} stopping="" onStop={stop} onShow={() => {}} />));
  await openEarlierRequests(element);
  const buttons = [...element.querySelectorAll("button")];
  expect(buttons.map(button => button.getAttribute("aria-label"))).toEqual([
    "Stop request 1: The same request", "Stop request 2: The same request",
  ]);
  await act(async () => buttons[1].click());
  const confirm = element.querySelector<HTMLButtonElement>('button[aria-label="Confirm stop request 2: The same request"]')!;
  await act(async () => confirm.click());
  expect(stop).toHaveBeenCalledExactlyOnceWith("b".repeat(32));
  await act(async () => root.unmount());
});

it("moves focus into confirmation and back to Stop when the user keeps the request", async () => {
  const element = document.createElement("div"); document.body.appendChild(element);
  const root = createRoot(element), stop = vi.fn();
  const item = { message_id: id, prompt: "A prior request", status: "unavailable", can_abandon: true };
  await act(async () => root.render(<OwnerRecovery items={[item]} stopping="" onStop={stop} onShow={() => {}} />));
  await openEarlierRequests(element);
  const initial = element.querySelector<HTMLButtonElement>('button[aria-label="Stop request 1: A prior request"]')!;
  initial.focus();
  await act(async () => initial.click());
  expect(document.activeElement?.textContent).toBe("Stop this request?");
  await act(async () => element.querySelector<HTMLButtonElement>('button[aria-label="Keep request 1: A prior request"]')!.click());
  expect(document.activeElement).toBe(element.querySelector('button[aria-label="Stop request 1: A prior request"]'));
  expect(stop).not.toHaveBeenCalled();
  await act(async () => root.unmount()); element.remove();
});

it("moves focus to the request when stop eligibility disappears during confirmation", async () => {
  const element = document.createElement("div"); document.body.appendChild(element);
  const root = createRoot(element), stop = vi.fn();
  const render = (can_abandon: boolean) => <OwnerRecovery items={[{ message_id: id, prompt: "A prior request", status: "unavailable", can_abandon }]} stopping="" onStop={stop} onShow={() => {}} />;
  await act(async () => root.render(render(true)));
  await openEarlierRequests(element);
  await act(async () => element.querySelector<HTMLButtonElement>("button")!.click());
  expect(document.activeElement?.textContent).toBe("Stop this request?");
  await act(async () => root.render(render(false)));
  expect(document.activeElement).toBe(element.querySelector(`#owner-recovery-${id}`));
  expect(element.querySelector("button")).toBeNull();
  expect(stop).not.toHaveBeenCalled();
  await act(async () => root.render(render(true)));
  expect(element.querySelector('[role="group"]')).toBeNull();
  await act(async () => root.unmount()); element.remove();
});

it("withholds stale stop and answer actions until requests are checked again", async () => {
  const element = document.createElement("div"); document.body.appendChild(element);
  const root = createRoot(element), stop = vi.fn(), show = vi.fn();
  const items = [
    { message_id: id, prompt: "Earlier request", status: "unavailable", can_abandon: true },
    { message_id: "b".repeat(32), prompt: "Ready answer", status: "ready", can_abandon: false },
  ];
  const render = (actionsEnabled: boolean) => <OwnerRecovery items={items} stopping="" actionsEnabled={actionsEnabled} onStop={stop} onShow={show} />;
  await act(async () => root.render(render(true)));
  await openEarlierRequests(element);
  await act(async () => element.querySelector<HTMLButtonElement>('button[aria-label^="Stop request 1"]')!.click());
  expect(document.activeElement?.textContent).toBe("Stop this request?");
  await act(async () => root.render(render(false)));
  expect(element.querySelectorAll("button")).toHaveLength(0);
  expect(element.textContent).toContain("An answer is ready");
  expect(document.activeElement).toBe(element.querySelector(`#owner-recovery-${id}`));
  expect(stop).not.toHaveBeenCalled(); expect(show).not.toHaveBeenCalled();
  await act(async () => root.render(render(true)));
  expect(element.querySelector('[role="group"]')).toBeNull();
  expect(element.querySelector('button[aria-label^="Show answer for request 2"]')).not.toBeNull();
  await act(async () => root.unmount()); element.remove();
});

it("keeps a live readback stop separate from Telegram warning dismissal", async () => {
  const element = document.createElement("div");
  const root = createRoot(element), stop = vi.fn(), triage = vi.fn(async () => {});
  const warningId = "b".repeat(32);
  await act(async () => root.render(<OwnerRecovery items={[
    { message_id: id, prompt: "Check an earlier action", status: "pending", can_abandon: false, can_cancel_active: true },
    { message_id: warningId, prompt: "Telegram response", status: "telegram_delivery_unconfirmed", can_abandon: false, can_dismiss: true },
  ]} stopping="" onStop={stop} onShow={() => {}} onTriage={triage} />));
  expect(element.textContent).toContain("Checking the earlier action");
  expect(element.querySelector(`#owner-recovery-${id} input`)).toBeNull();
  const warning = element.querySelector(`#owner-recovery-${warningId}`)!;
  expect(warning.querySelector('button[aria-label^="Stop"]')).toBeNull();
  await act(async () => warning.querySelector<HTMLInputElement>("input")!.click());
  const dismiss = [...element.querySelectorAll("button")].find(button => button.textContent === "Dismiss selected (1)")!;
  await act(async () => dismiss.click());
  expect(triage).toHaveBeenCalledExactlyOnceWith([warningId], true);
  expect(stop).not.toHaveBeenCalled();
  await act(async () => element.querySelector<HTMLButtonElement>('button[aria-label="Stop check: Check an earlier action"]')!.click());
  expect(stop).not.toHaveBeenCalled();
  await act(async () => element.querySelector<HTMLButtonElement>('div[role="group"] button[aria-label="Stop check: Check an earlier action"]')!.click());
  expect(stop).toHaveBeenCalledExactlyOnceWith(id);
  expect(triage).toHaveBeenCalledOnce();
  await act(async () => root.unmount());
});
