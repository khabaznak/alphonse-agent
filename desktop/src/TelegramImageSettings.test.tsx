// @vitest-environment jsdom
import { act } from "react";
import { createRoot } from "react-dom/client";
import { expect, it, vi } from "vitest";
import { daemonRequest } from "./api";
import { TelegramImageSettings } from "./TelegramImageSettings";

vi.mock("./api", () => ({ daemonRequest: vi.fn() }));
(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

it("requires opt-in per chat, refreshes the address token and allows deletion with storage locked", async () => {
  const first = { address_id: "first", enabled: false, label: "Personal" };
  const second = { address_id: "second", enabled: false, label: "Other" };
  const saved = { ...first, enabled: true, address_id: "renewed" };
  const request = vi.mocked(daemonRequest).mockResolvedValueOnce({ available: true, chats: [first, second] })
    .mockResolvedValueOnce({ available: false, chats: [saved, second] })
    .mockResolvedValueOnce({ available: false, chats: [first, second] });
  const element = document.body.appendChild(document.createElement("div"));
  const root = createRoot(element);
  const buttons = () => Array.from(element.querySelectorAll("button"));
  const click = async (label: string) => act(async () => buttons().find(b => b.textContent === label)!.click());
  try {
    await act(async () => root.render(<TelegramImageSettings user="nora" />));
    expect(request).toHaveBeenCalledExactlyOnceWith("owner_image_permissions", { user: "nora" });
    await click("Save new images");
    expect(request).toHaveBeenLastCalledWith("owner_image_permissions", { user: "nora", address_id: "first", enabled: true });
    expect(buttons()[1].disabled).toBe(true);
    await click("Stop saving…");
    expect(element.textContent).not.toContain("will appear");
    await click("Cancel");
    expect(request).toHaveBeenCalledTimes(2);
    await click("Stop saving…");
    await click("Stop and delete copies");
    expect(request).toHaveBeenLastCalledWith("owner_image_permissions", { user: "nora", address_id: "renewed", enabled: false });
    expect(element.textContent).toContain("saved copies removed");
  } finally {
    await act(async () => root.unmount());
    element.remove();
  }
});
