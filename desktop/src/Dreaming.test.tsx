// @vitest-environment jsdom
import { act } from "react";
import { createRoot } from "react-dom/client";
import { describe, expect, it, vi } from "vitest";
import { DreamSettings, DreamSuggestions } from "./Dreaming";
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

describe("Dreaming source access", () => {
  const integrations = { home_assistant: "private-h" };
  const offer = { id: "one", title: "Make a list?", reason: "A weekly chore", draft: "Please prepare a list.",
    sources: [{ date: "Dec 11", source: "Home Assistant", text: "3 lights on" }] };
  const settingsView = <DreamSettings active />;
  const conversation = <DreamSuggestions blocked={false} onDraft={vi.fn()} onWithdraw={vi.fn()} />;

  async function render(view: React.ReactElement, check: (target: HTMLDivElement) => Promise<void>) {
    const target = document.createElement("div");
    const root = createRoot(target);
    try {
      await act(async () => root.render(view));
      await check(target);
    } finally { await act(async () => root.unmount()); }
  }

  function button(target: HTMLElement, text: string) {
    return [...target.querySelectorAll("button")].find(b => b.textContent === text)!;
  }

  it("keeps optional sources off by default and transmits only each scope's selections", async () => {
    let stored = { ...settings, integrations, enabled: true, pending_consent: false,
      integration_reasons: { gmail: "Pending provider review.", calendar: "Pending calendar review.", outlook: "Pending provider review." } };
    request.mockReset().mockImplementation(async (method, params) => {
      if (method === "set_dream_settings") stored = { ...stored, ...params, pending_consent: params.enabled };
      return stored;
    });
    await render(settingsView, async target => {
      const check = (name: string) => target.querySelector<HTMLInputElement>(`[aria-label="${name}"]`)!;
      const save = () => act(async () => button(target, "Save changes").click());
      expect(target.querySelectorAll(".dream-sources input:checked")).toHaveLength(0);
      expect(target.textContent).not.toContain("private-");
      expect(target.textContent).toContain("read-only");
      await act(async () => check("Scope 1 Home Assistant").click());
      expect(check("Scope 2 Google Calendar").disabled).toBe(true);
      expect(target.textContent).toContain("Pending calendar review.");
      expect(check("Scope 2 Home Assistant").checked).toBe(false);
      await act(async () => button(target, "+ Add scope").click());
      expect(check("Scope 3 Google Calendar").checked).toBe(false);
      await save();
      const params = request.mock.calls.find(([method]) => method === "set_dream_settings")![1];
      expect(params).not.toHaveProperty("integrations");
      expect(params.scopes).toEqual([
        { frequency: "daily", days: 1, integrations: { home_assistant: integrations.home_assistant } },
        { frequency: "weekly", days: 7 },
        { frequency: "monthly", days: 90 },
      ]);
      expect(target.textContent).toContain("Open Conversation");
      await act(async () => check("Allow dreaming").click());
      await save();
      expect(stored.scopes.every(scope => !("integrations" in scope))).toBe(true);
    });
  });

  it("saves Google selections independently and lets the owner withdraw one without changing another", async () => {
    const gmail = { gmail: "private-mail" }, calendar = { calendar: "private-calendar" };
    let stored = { ...settings, enabled: true, integrations: { ...gmail, ...calendar, ...integrations } };
    request.mockReset().mockImplementation(async (method, params) => {
      if (method === "set_dream_settings") stored = { ...stored, ...params, pending_consent: true };
      return stored;
    });
    await render(settingsView, async target => {
      const check = (name: string) => target.querySelector<HTMLInputElement>(`[aria-label="${name}"]`)!;
      const toggle = (name: string) => act(async () => check(name).click());
      const save = () => act(async () => button(target, "Save changes").click());
      expect(target.querySelectorAll(".dream-sources input:checked")).toHaveLength(0);
      expect(check("Scope 1 Outlook").disabled).toBe(true);
      await toggle("Scope 1 Gmail");
      await toggle("Scope 2 Google Calendar");
      await toggle("Scope 2 Home Assistant");
      await act(async () => button(target, "+ Add scope").click());
      expect(check("Scope 3 Gmail").checked).toBe(false);
      expect(check("Scope 3 Google Calendar").checked).toBe(false);
      await save();
      expect(stored.scopes).toEqual([
        { ...settings.scopes[0], integrations: gmail },
        { ...settings.scopes[1], integrations: { ...calendar, ...integrations } },
        { frequency: "monthly", days: 90 },
      ]);
      expect(target.textContent).toContain("Open Conversation");
      expect(target.textContent).not.toContain("private-");
      await toggle("Scope 2 Google Calendar");
      await save();
      expect(stored.scopes.slice(0, 2)).toEqual([
        { ...settings.scopes[0], integrations: gmail }, { ...settings.scopes[1], integrations },
      ]);
    });
  });

  it("requires explicit selection of a replacement and removal of an unavailable connection", async () => {
    request.mockReset().mockResolvedValue({ ...settings, enabled: true, integrations,
      scopes: [{ ...settings.scopes[0], integrations: { home_assistant: "old", outlook: "old" } }] });
    await render(settingsView, async target => {
      expect(target.textContent).toContain("Home Assistant changed");
      expect(target.textContent).toContain("Outlook is unavailable");
      const home = target.querySelector<HTMLInputElement>('[aria-label="Scope 1 Home Assistant"]')!;
      expect(home.checked).toBe(false);
      expect(target.querySelector<HTMLInputElement>('[aria-label="Scope 1 Outlook"]')!.disabled).toBe(true);
      await act(async () => home.click());
      expect(button(target, "Save changes").disabled).toBe(true);
      await act(async () => target.querySelector<HTMLButtonElement>('[aria-label="Remove scope 1 Outlook access"]')!.click());
      await act(async () => button(target, "Save changes").click());
      expect(request).toHaveBeenLastCalledWith("set_dream_settings", expect.objectContaining({
        scopes: [{ ...settings.scopes[0], integrations }],
      }));
      expect(target.textContent).toContain("Couldn’t confirm");
    });
  });

  it.each(["approve", "decline", "refused"])("requires informed, revision-bound consent for Home Assistant access (%s)", async mode => {
    const consent = { revision: 5, provider: settings.provider, scopes: [{ ...settings.scopes[1], integrations }] };
    let pending = true;
    request.mockReset().mockImplementation(async method => {
      if (method === "dream_consent") {
        pending = mode === "refused";
        return { ok: !pending };
      }
      return pending ? { items: [], consent } : { items: mode === "approve" ? [offer] : [] };
    });
    await render(conversation, async target => {
      expect(target.textContent).toContain("Weekly · Past 7 days");
      expect(target.textContent).toContain(settings.provider);
      expect(target.textContent).toContain("count of matching lights on");
      expect(target.textContent).toContain("outside your home");
      expect(target.textContent).toContain("expire after 24 hours");
      expect(target.textContent).toContain("household permission");
      expect(target.textContent).not.toContain("private-");
      const approve = button(target, "Allow scheduled reviews");
      expect(approve.disabled).toBe(true);
      if (mode !== "decline") {
        await act(async () => target.querySelector("input")!.click());
        expect(approve.disabled).toBe(false);
      }
      await act(async () => (mode === "decline" ? button(target, "Decline") : approve).click());
      expect(request).toHaveBeenCalledWith("dream_consent", mode === "decline"
        ? { revision: 5, approve: false } : { revision: 5, approve: true, household_permission: true });
      if (mode === "approve") expect(target.textContent).toContain("Home Assistant · Dec 11");
      if (mode === "decline") expect(target.textContent).toContain("Optional sources cleared");
      if (mode === "refused") expect(target.textContent).toContain("Couldn’t confirm your choice");
    });
  });

  it.each(["gmail", "calendar", "mixed", "decline"])("requires a separate local Google decision (%s)", async mode => {
    const mixed = mode === "mixed";
    const scopes = [
      { ...settings.scopes[0], integrations: mode === "calendar" ? {} : { gmail: "private-mail" } },
      { ...settings.scopes[1], integrations: mode === "gmail" ? {} : { calendar: "private-calendar", ...(mixed && integrations) } },
    ];
    request.mockReset().mockResolvedValueOnce({ items: [], consent: { revision: 7, provider: settings.provider, scopes } })
      .mockResolvedValueOnce({ ok: true }).mockResolvedValue({ items: [] });
    await render(conversation, async target => {
      expect(target.textContent).toContain("no Google results to the model");
      expect(target.textContent).toContain("memory only");
      expect(target.textContent).toContain("Limited Use");
      expect(target.querySelector("a")?.href).toBe("https://developers.google.com/terms/api-services-user-data-policy");
      expect(target.textContent?.includes("message previews")).toBe(mode !== "calendar");
      expect(target.textContent?.includes("event details")).toBe(mode !== "gmail");
      expect(target.textContent).not.toContain("private-");
      const approve = button(target, "Allow scheduled reviews");
      expect(approve.disabled).toBe(true);
      const checks = target.querySelectorAll("input");
      expect(checks).toHaveLength(mixed ? 2 : 1);
      if (mode === "decline") {
        await act(async () => button(target, "Decline").click());
        expect(request).toHaveBeenCalledWith("dream_consent", { revision: 7, approve: false });
        return;
      }
      await act(async () => checks[0].click());
      if (mixed) {
        expect(approve.disabled).toBe(true);
        expect(checks[1].parentElement!.textContent).toContain("(weekly)");
        await act(async () => checks[1].click());
      }
      expect(approve.disabled).toBe(false);
      await act(async () => approve.click());
      expect(request).toHaveBeenCalledWith("dream_consent", {
        revision: 7, approve: true, google_local_only: true, ...(mixed && { household_permission: true }),
      });
    });
  });

  it("blocks consent to a legacy Outlook review", async () => {
    request.mockReset().mockResolvedValueOnce({ items: [], consent: { revision: 5, provider: settings.provider,
      scopes: [{ ...settings.scopes[1], integrations: { outlook: "sample" } }] } });
    await render(conversation, async target => {
      expect(target.querySelector("input")).toBeNull();
      expect(button(target, "Allow scheduled reviews").disabled).toBe(true);
      expect(target.textContent).toContain("unsupported");
    });
  });

  it.each(["revoked", "offline"])("withdraws a draft when a refresh finds access %s", async state => {
    const withdraw = vi.fn();
    request.mockReset().mockResolvedValueOnce({ items: [offer] });
    if (state === "revoked") request.mockResolvedValueOnce({ items: [] });
    else request.mockRejectedValueOnce(new Error("offline"));
    await render(<DreamSuggestions blocked draftId="one" onDraft={vi.fn()} onWithdraw={withdraw} />, async target => {
      expect(target.textContent).toContain(offer.title);
      expect(withdraw).not.toHaveBeenCalled();
      await act(async () => { window.dispatchEvent(new Event("focus")); });
      expect(withdraw).toHaveBeenCalledOnce();
      expect(target.textContent).not.toContain(offer.title);
    });
  });

  it("opts into on-device analysis per scope and clears the flag with the last Google source", async () => {
    const gmail = { gmail: "mail" }, calendar = { calendar: "events" };
    let stored = { ...settings, enabled: true, integrations: { ...gmail, ...calendar, ...integrations },
      scopes: [{ ...settings.scopes[0], integrations: gmail }, { ...settings.scopes[1], integrations: { ...calendar, ...integrations } }] };
    request.mockReset().mockImplementation(async (method, params) => {
      if (method === "set_dream_settings") stored = { ...stored, ...params };
      return stored;
    });
    await render(settingsView, async target => {
      const input = (label: string) => target.querySelector<HTMLInputElement>(`input[aria-label="${label}"]`);
      const toggle = (label: string) => act(async () => input(label)!.click());
      const save = () => act(async () => button(target, "Save changes").click());
      expect(input("Scope 2 on-device analysis")?.checked).toBe(false);
      await toggle("Scope 2 on-device analysis");
      await save();
      expect(stored.scopes[0]).not.toHaveProperty("semantic");
      expect(stored.scopes[1]).toHaveProperty("semantic", true);
      await toggle("Scope 2 Google Calendar");
      expect(input("Scope 2 on-device analysis")).toBeNull();
      await save();
      expect(stored.scopes[1]).toEqual({ ...settings.scopes[1], integrations });
      expect(stored.scopes[1]).not.toHaveProperty("semantic");
    });
  });

  it("allows only removal when the on-device model is unavailable", async () => {
    const gmail = { gmail: "mail" };
    request.mockReset().mockResolvedValue({ ...settings, enabled: true, integrations: gmail, semantic_unavailable: "Model offline.",
      scopes: [{ ...settings.scopes[0], integrations: gmail, semantic: true }, { ...settings.scopes[1], integrations: gmail }] });
    await render(settingsView, async target => {
      const checks = target.querySelectorAll<HTMLInputElement>(".dream-prepare input");
      expect(target.textContent).toContain("Model offline.");
      expect(checks[0].disabled).toBe(false);
      expect(checks[1].disabled).toBe(true);
      await act(async () => checks[0].click());
      expect(checks[0].disabled).toBe(true);
      expect(button(target, "Save changes").disabled).toBe(false);
    });
  });

  it("discloses local preview processing before approving analysis", async () => {
    const scopes = [{ ...settings.scopes[0], semantic: true, integrations: { gmail: "mail" } }];
    request.mockReset().mockResolvedValueOnce({ items: [], consent: { revision: 9, provider: settings.provider, scopes } })
      .mockResolvedValueOnce({ ok: true }).mockResolvedValue({ items: [] });
    await render(conversation, async target => {
      expect(target.textContent).toContain("Gmail Inbox subjects and previews");
      expect(target.textContent).toContain("Apple’s built-in language model");
      expect(target.textContent).toContain("No Google records or insights go to Codex");
      const approve = button(target, "Allow scheduled reviews");
      expect(approve.disabled).toBe(true);
      await act(async () => target.querySelector("input")!.click());
      await act(async () => approve.click());
      expect(request).toHaveBeenCalledWith("dream_consent", {
        revision: 9, approve: true, google_local_only: true, semantic_review: true,
      });
    });
  });

  it("displays restricted suggestions without drafting, sending, or undoing dismissal", async () => {
    request.mockReset().mockResolvedValueOnce({ items: [{ ...offer, private_only: true, draft: undefined }] })
      .mockResolvedValueOnce({ ok: true }).mockResolvedValue({ items: [] });
    await render(conversation, async target => {
      expect(target.textContent).toContain(offer.title);
      expect(target.textContent).toContain("On this Mac only");
      expect(button(target, "Draft a request")).toBeUndefined();
      await act(async () => button(target, "Dismiss").click());
      expect(request).toHaveBeenCalledWith("dream_suggestion", { id: offer.id, action: "dismiss" });
      expect(button(target, "Undo")).toBeUndefined();
      expect(target.textContent).not.toContain(offer.title);
    });
  });
});
