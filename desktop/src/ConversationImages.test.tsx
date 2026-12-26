// @vitest-environment jsdom
import { act } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { ConversationMessage } from "./ConversationMessage";
import { desktopHistoryMessages, type HistoryResponse } from "./conversationHistory";
import { ReadingOwner } from "./ReadAloud";
import { daemonRequest } from "./api";

vi.mock("./api", () => ({ daemonRequest: vi.fn() }));
(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
const file = { name: "menu.png", position: 0, mime_type: "image/png", available: true };
const record = { role: "user" as const, source: "telegram", id: "1".repeat(32), content: "Dinner\n\n[menu.png]",
  image_event_id: "photo", images: [file] };
const fixture: HistoryResponse = { private_cards_checked: true, messages: [record] };
const image = { mime_type: "image/png", data_base64: "aW1hZ2U=" };
let element: HTMLElement;
let root: ReturnType<typeof createRoot>;
beforeEach(() => {
  element = document.body.appendChild(document.createElement("div"));
  root = createRoot(element);
  vi.mocked(daemonRequest).mockResolvedValue(image);
  HTMLDialogElement.prototype.showModal = function () { this.open = true; };
  HTMLDialogElement.prototype.close = function () { this.open = false; this.dispatchEvent(new Event("close")); };
});
afterEach(async () => {
  await act(async () => root.unmount());
  element.remove();
  vi.resetAllMocks();
});
async function render(history = fixture, current = "owner") {
  const [message] = desktopHistoryMessages(history, "owner");
  await act(async () => root.render(<ReadingOwner.Provider value={current}>
    <ConversationMessage message={message} timezone="UTC" />
  </ReadingOwner.Provider>));
}

it("loads authenticated previews in place, rechecking before opening, and restores the caption", async () => {
  await render();
  expect(element.textContent).toContain("Telegram");
  expect(element.textContent).toContain("Dinner");
  expect(element.textContent).not.toContain("[menu.png]");
  expect(element.querySelector("img")?.src).toBe("data:image/png;base64,aW1hZ2U=");
  expect(daemonRequest).toHaveBeenCalledExactlyOnceWith("owner_conversation_image", {
    event_id: "photo", position: 0, user: "owner",
  });
  const preview = element.querySelector("button")!;
  await act(async () => preview.click());
  expect(element.querySelector("dialog")!.open).toBe(true);
  await act(async () => element.querySelector("dialog button")!.dispatchEvent(new MouseEvent("click", { bubbles: true })));
  expect(element.querySelector("dialog img")).toBeNull();
  vi.mocked(daemonRequest).mockRejectedValueOnce(new Error("revoked"));
  await act(async () => preview.click());
  expect(element.textContent).toContain("Image unavailable");
  expect(element.querySelector("img")).toBeNull();
});

it("never fetches unverified, foreign, unsupported or missing images", async () => {
  await render({ ...fixture, private_cards_checked: false });
  expect(element.textContent).toContain("[menu.png]");
  await render(fixture, "other");
  await render({ ...fixture, messages: [{ ...record, images: [{ ...file, mime_type: "image/svg+xml" }] }] });
  await render({ ...fixture, messages: [{ ...record, images: [{ ...file, available: false }] }] });
  expect(element.textContent).toContain("Image unavailable");
  expect(daemonRequest).not.toHaveBeenCalled();
});

it("drops delayed previews following an owner switch", async () => {
  let resolve!: (data: typeof image) => void;
  vi.mocked(daemonRequest).mockReturnValueOnce(new Promise(done => { resolve = done; }));
  await render();
  await render(fixture, "other");
  await act(async () => resolve(image));
  expect(element.querySelector("img")).toBeNull();
});

it("keeps mixed file labels and literal caption text, including an earlier bracketed filename", async () => {
  await render({ ...fixture, messages: [{ ...record, source: "desktop", content: "[menu.png]\n\n[notes.txt]\n[menu.png]",
    images: [{ ...file, position: 1 }] }] });
  expect(element.querySelector(".conversation-image-caption")?.textContent).toBe("[menu.png]\n\n[notes.txt]");
  expect(element.querySelector("img")).toBeTruthy();
});
