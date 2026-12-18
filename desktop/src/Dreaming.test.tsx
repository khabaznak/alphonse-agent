// @vitest-environment jsdom
import { act } from "react";
import { createRoot } from "react-dom/client";
import { describe, expect, it, vi } from "vitest";
import { DreamSettings } from "./Dreaming";
import { canOpenSettingsSection } from "./layoutState";

const request = vi.hoisted(() => vi.fn());
vi.mock("./api", () => ({ daemonRequest: request }));
(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const settings = {
  enabled: false, revision: 3, scopes: [{ frequency: "daily", days: 1 }, { frequency: "weekly", days: 7 }],
  windowed: true, start: "22:00", end: "06:00", idle: true,
  timezone: "America/Mexico_City", provider: "OpenAI Codex · model", status: "Off", paused: false,
};

describe("Dreaming settings", () => {
  it("discloses the provider before opt-in and saves independent cadence and lookback", async () => {
    expect(canOpenSettingsSection("dreaming", false)).toBe(false);
    request.mockReset().mockImplementation(async (_, params) => ({ ...settings, ...params }));
    const target = document.createElement("div");
    const root = createRoot(target);
    const button = (text: string) => [...target.querySelectorAll("button")].find(b => b.textContent === text);
    const click = (text: string) => act(async () => button(text)!.click());
    try {
      await act(async () => root.render(<DreamSettings active />));
      expect(target.textContent).toContain(settings.provider);
      expect(target.querySelectorAll("select")).toHaveLength(0);
      await act(async () => target.querySelector<HTMLInputElement>('[role="switch"]')!.click());
      expect(target.textContent).toContain("the next day");
      await click("+ Add scope");
      expect(button("+ Add scope")).toBeUndefined();
      const select = target.querySelectorAll("select")[2];
      await act(async () => { select.value = "yearly"; select.dispatchEvent(new Event("change", { bubbles: true })); });
      const end = target.querySelectorAll<HTMLInputElement>('input[type="time"]')[1];
      const changeTime = (value: string) => act(async () => {
        Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!.call(end, value);
        end.dispatchEvent(new Event("input", { bubbles: true }));
      });
      await changeTime("22:00");
      expect(button("Save changes")?.disabled).toBe(true);
      await changeTime("05:00");
      expect(request).toHaveBeenCalledTimes(1);
      await click("Save changes");
      expect(request).toHaveBeenCalledWith("set_dream_settings", {
        revision: 3, provider: settings.provider, start: "22:00", end: "05:00", enabled: true,
        idle: true, commitments: false, windowed: true, scopes: [...settings.scopes, { frequency: "yearly", days: 90 }],
      });
    } finally { await act(async () => root.unmount()); }
  });

  it("requires separate consent and verifies withdrawal", async () => {
    let stored = { ...settings, enabled: true, commitments: false };
    request.mockReset().mockImplementation(async (_, params) => {
      stored = { ...stored, ...params };
      return stored;
    });
    const target = document.createElement("div");
    const root = createRoot(target);
    try {
      await act(async () => root.render(<DreamSettings active />));
      const toggle = () => [...target.querySelectorAll("label")]
        .find(x => x.textContent?.includes("at-risk commitments"))!.querySelector("input")!;
      const save = () => act(async () => [...target.querySelectorAll("button")]
        .find(x => x.textContent === "Save changes")!.click());
      expect(toggle().checked).toBe(false);
      await act(async () => toggle().click());
      await save();
      expect(request).toHaveBeenCalledWith("set_dream_settings", expect.objectContaining({ commitments: true }));
      await act(async () => toggle().click());
      request.mockResolvedValueOnce({ ...settings, enabled: true, commitments: true });
      await save();
      expect(request).toHaveBeenLastCalledWith("set_dream_settings", expect.objectContaining({ commitments: false }));
      expect(target.textContent).toContain("Couldn’t confirm");
    } finally { await act(async () => root.unmount()); }
  });

  it("lets the owner give fresh consent after a provider change", async () => {
    request.mockReset().mockResolvedValue({ ...settings, enabled: true, paused: true, status: "Paused" });
    const target = document.createElement("div");
    const root = createRoot(target);
    try {
      await act(async () => root.render(<DreamSettings active />));
      expect(target.textContent).toContain("Paused");
      expect(target.querySelector<HTMLButtonElement>(".dream-primary")?.disabled).toBe(false);
      expect(request).toHaveBeenCalledExactlyOnceWith("get_dream_settings");
    } finally { await act(async () => root.unmount()); }
  });
});
