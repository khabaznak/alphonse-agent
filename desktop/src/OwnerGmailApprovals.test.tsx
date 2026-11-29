// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { OwnerGmailApprovals } from "./OwnerGmailApprovals";
import type { OwnerRequest } from "./ownerConversation";

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const search = { approval_id: "search-fixture", tool: "search", choices: ["ALLOW_ONCE", "ALLOW_TOOL_ALWAYS", "DENY_ONCE"] };
const read = { approval_id: "read-fixture", tool: "read", choices: ["ALLOW_ONCE", "DENY_ONCE"] };
let element: HTMLElement;
let root: Root;

async function mount(request: unknown) {
  await act(async () => root.render(<OwnerGmailApprovals request={request as OwnerRequest} />));
}

function button(label: string) {
  return [...element.querySelectorAll("button")].find(button => button.textContent === label);
}

beforeEach(() => {
  vi.useFakeTimers();
  element = document.body.appendChild(document.createElement("main"));
  root = createRoot(element);
});

afterEach(async () => {
  await act(async () => root.unmount());
  element.remove();
  vi.useRealTimers();
});

it("discovers sequential requests and sends only the chosen action and opaque ID", async () => {
  let pending: typeof search[] = [];
  const request = vi.fn(async (method: string, params: Record<string, unknown>) => {
    if (method === "owner_gmail_approval_list") return { items: pending };
    if (params.approval_id === search.approval_id) pending = [read];
    else pending = [];
    return { status: "accepted" };
  });
  await mount(request);
  expect(element.textContent).toBe("");
  expect(request).toHaveBeenCalledExactlyOnceWith("owner_gmail_approval_list", {});

  const draft = document.body.appendChild(document.createElement("textarea"));
  draft.focus();
  pending = [search];
  await act(async () => vi.advanceTimersByTimeAsync(1000));
  expect(document.activeElement).toBe(draft);
  draft.remove();
  expect(element.textContent).toContain("search Gmail");
  expect(element.textContent).toContain("for this action for up to 90 days");
  expect(element.textContent).toContain("Deny once stops this step.");
  expect(element.innerHTML).not.toContain(search.approval_id);
  await act(async () => {
    button("Always allow this action")?.click();
    button("Deny once")?.click();
  });
  expect(request.mock.calls.filter(([method]) => method === "owner_gmail_approval_choose")).toEqual([
    ["owner_gmail_approval_choose", { approval_id: search.approval_id, choice: "ALLOW_TOOL_ALWAYS" }],
  ]);
  expect(element.textContent).toContain("read a Gmail message");
  expect(button("Always allow this action")).toBeUndefined();
  expect(element.textContent).not.toContain("90 days");
  await act(async () => button("Deny once")?.click());
  expect(request).toHaveBeenCalledWith("owner_gmail_approval_choose", { approval_id: read.approval_id, choice: "DENY_ONCE" });
  expect(element.textContent).toBe("");
});

it("disables a choice in flight and refreshes the request after an unconfirmed response", async () => {
  let rejectChoice: (error: Error) => void = () => {};
  const refused = new Promise<never>((_, reject) => { rejectChoice = reject; });
  const request = vi.fn((method: string) => method === "owner_gmail_approval_list"
    ? Promise.resolve({ items: [search] })
    : refused);
  await mount(request);
  await act(async () => button("Allow once")?.click());
  expect(button("Allow once")?.disabled).toBe(true);
  await act(async () => rejectChoice(new Error("raw private provider error")));
  expect(request.mock.calls.filter(([method]) => method === "owner_gmail_approval_list")).toHaveLength(2);
  expect(element.textContent).toContain("couldn’t confirm your choice");
  expect(element.textContent).not.toContain("raw private provider error");
  expect(button("Allow once")?.disabled).toBe(false);
});

it("does not surface unsupported choices or expose extra provider fields", async () => {
  let pending = [{ ...search, choices: ["UNSUPPORTED"], subject: "private email subject" }];
  const request = vi.fn(async () => ({ items: pending }));
  await mount(request);
  expect(element.textContent).toBe("");
  pending = [{ ...search, subject: "private email subject" }];
  await act(async () => vi.advanceTimersByTimeAsync(1000));
  expect(element.textContent).toContain("Google needs your permission");
  expect(element.textContent).not.toContain("private email subject");
});
