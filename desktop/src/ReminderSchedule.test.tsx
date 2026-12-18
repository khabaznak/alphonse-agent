// @vitest-environment jsdom
import { act } from "react";
import { createRoot } from "react-dom/client";
import { expect, it, vi } from "vitest";
import * as api from "./api";
import { ReminderSchedule } from "./ReminderSchedule";

it("requires a current monthly preview and ignores an older response", async () => {
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  let finishFirst!: (result: unknown) => void;
  const first = new Promise(resolve => { finishFirst = resolve; });
  const preview = { due_at: "2028-02-29T07:00:00+00:00", timezone: "UTC" };
  const request = vi.spyOn(api, "daemonRequest").mockImplementation(async (method, params) => {
    if (method === "owner_reminder_list") return { reminders: [] };
    if (method === "owner_reminder_monthly_preview") {
      if (params?.month_day === 31) return first;
      if (params?.month_day === -1) return preview;
    }
    if (method === "owner_reminder_series_create") return { ...preview, series_id: "series" };
    throw Error("Unavailable");
  });
  const container = document.createElement("div");
  document.body.append(container);
  const root = createRoot(container);
  const button = (label: string) => Array.from(container.querySelectorAll("button"))
    .find(button => button.textContent?.trim() === label)!;
  const choose = (index: number, value: string) => act(async () => {
    const select = container.querySelectorAll("select")[index];
    select.value = value;
    select.dispatchEvent(new Event("change", { bubbles: true }));
  });
  try {
    await act(async () => root.render(<ReminderSchedule owner="fixture" timezone="UTC" />));
    await act(async () => button("New reminder").click());
    container.querySelector<HTMLInputElement>('[name="message"]')!.value = "Budget";
    await choose(0, "monthly");
    expect(button("Save series").disabled).toBe(true);
    await choose(1, "31");
    expect(container.textContent).toContain("Months without day 31 are skipped");
    await choose(1, "15");
    expect(container.textContent).toContain("Preview unavailable");
    expect(button("Save series").disabled).toBe(true);
    await choose(1, "-1");
    await act(async () => finishFirst({ ...preview, due_at: "2028-03-31T07:00:00+00:00" }));
    expect(button("Save series").disabled).toBe(false);
    await act(async () => button("Save series").click());
    expect(request).toHaveBeenCalledWith("owner_reminder_series_create", {
      message: "Budget", local_time: "07:00", weekdays: [], month_day: -1, preview,
      request_id: expect.stringMatching(/^[0-9a-f]{32}$/),
    });
  } finally {
    await act(async () => root.unmount());
    container.remove();
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  }
});
