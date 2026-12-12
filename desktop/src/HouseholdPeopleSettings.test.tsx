// @vitest-environment jsdom
import { act, type ReactNode } from "react";
import { createRoot } from "react-dom/client";
import { afterAll, afterEach, beforeAll, describe, expect, it, vi } from "vitest";
import { MemberDesktop } from "./MemberDesktop";
import { HouseholdPeopleSettings, MemberPreferencesSettings } from "./HouseholdPeopleSettings";
import type { ContextRecord, HouseholdProfile, MemberPreferences } from "./householdContextApi";

const invoke = vi.hoisted(() => vi.fn());
vi.mock("@tauri-apps/api/core", () => ({ invoke }));
const daemonRequest = vi.hoisted(() => vi.fn());
vi.mock("./api", () => ({ daemonRequest }));
(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const owner = { user_id: "owner", display_name: "Paz Ramos", role: "admin", is_active: true, addresses: [] };
const member = { user_id: "member", display_name: "Jo Ramos", role: "member", is_active: true, addresses: [{ is_active: true }] };
const profile: HouseholdProfile = {
  interaction_defaults: "Ask before sending messages.",
  notes: [{ title: "Sunday", content: "Make time for the park." }],
  people: [
    { person_id: "paz", name: owner.display_name, kind: "person", user_id: owner.user_id },
    { person_id: "dog", name: "Timo", kind: "pet", user_id: null },
  ],
  relationships: [],
};
const initialPreferences: MemberPreferences = {
  address_name: "Jo", language: "es", communication: "", accessibility: "",
};

async function mount() {
  const host = document.body.appendChild(document.createElement("div"));
  const root = createRoot(host);
  const button = (name: string | RegExp, scope = host as ParentNode) => {
    const button = [...scope.querySelectorAll("button")].find(node => {
      const text = node.getAttribute("aria-label") ?? node.textContent?.trim() ?? "";
      return typeof name === "string" ? text === name : name.test(text);
    });
    if (!button) throw new Error(`Missing button ${name} in ${scope.textContent}`);
    return button;
  };
  const setValue = async (element: HTMLInputElement | HTMLTextAreaElement | HTMLSelectElement, value: string) => {
    await act(async () => {
      Object.getOwnPropertyDescriptor(Object.getPrototypeOf(element), "value")?.set?.call(element, value);
      element.dispatchEvent(new Event(element instanceof HTMLSelectElement ? "change" : "input", { bubbles: true }));
    });
  };
  return {
    host,
    render: async (node: ReactNode) => act(async () => root.render(node)),
    button,
    click: async (name: string | RegExp, scope?: ParentNode) => act(async () => { button(name, scope).focus(); button(name, scope).click(); }),
    dialog: () => host.querySelector("dialog[open]") as HTMLDialogElement,
    setValue,
    close: async () => { await act(async () => root.unmount()); host.remove(); },
  };
}

// jsdom has the dialog element but does not implement its native modal methods.
beforeAll(() => {
  Object.defineProperties(HTMLDialogElement.prototype, {
    showModal: { configurable: true, value(this: HTMLDialogElement) { this.open = true; } },
    close: { configurable: true, value(this: HTMLDialogElement) { this.open = false; } },
  });
});
afterEach(() => { daemonRequest.mockReset(); invoke.mockReset(); vi.useRealTimers(); });
afterAll(() => {
  Reflect.deleteProperty(HTMLDialogElement.prototype, "showModal");
  Reflect.deleteProperty(HTMLDialogElement.prototype, "close");
});

describe("People and My preferences", () => {

  it("refreshes clean People views after a profile edit in another Settings tab", async () => {
    let saved: ContextRecord<HouseholdProfile> = { status: "available", revision: 4, value: profile };
    daemonRequest.mockImplementation(async (method, parameters) => {
      if (method === "users") return { users: [owner] };
      if (parameters.action === "read_profile") return saved;
      throw new Error(method);
    });
    const ui = await mount();
    const render = (active: boolean) => ui.render(
      <HouseholdPeopleSettings user="owner" isAdmin active={active} onManageAccounts={() => {}} />,
    );
    try {
      await render(true);
      expect(ui.host.textContent).toContain(owner.display_name);
      await render(false);
      saved = { ...saved, revision: 5, value: {
        ...profile, people: [...profile.people, { person_id: "jo", kind: "person", name: member.display_name, user_id: null }],
      } };
      await render(true);
      expect(ui.host.textContent).toContain(member.display_name);

      await ui.click("Add person");
      const name = ui.dialog().querySelector("input")!;
      await ui.setValue(name, "Draft name");
      await render(false);
      await render(true);
      expect(name.value).toBe("Draft name");
      expect(daemonRequest.mock.calls.filter(([, params]) => params?.action === "read_profile")).toHaveLength(2);
    } finally {
      await ui.close();
    }
  });

  it("saves a person without an account, resumes setup, links an active account, and reports an unverified route", async () => {
    let saved: ContextRecord<HouseholdProfile> = { status: "available", revision: 4, value: profile };
    let accounts: (typeof owner | typeof member)[] = [owner];
    const onManageAccounts = vi.fn();
    daemonRequest.mockImplementation(async (method, parameters) => {
      if (method === "users") return { users: accounts };
      if (parameters.action === "read_profile") return saved;
      if (parameters.action === "save_profile") {
        expect(parameters.expected_revision).toBe(saved.revision);
        saved = { status: "saved", revision: saved.revision + 1, value: parameters.profile };
        return saved;
      }
      throw new Error(method);
    });
    const ui = await mount();
    try {
      await ui.render(<HouseholdPeopleSettings user="owner" isAdmin onManageAccounts={onManageAccounts}/>);
      await ui.click("Add person");
      expect(document.activeElement).toBe(ui.dialog().querySelector("input"));
      await act(async () => ui.dialog().dispatchEvent(new Event("cancel", { cancelable: true })));
      expect(document.activeElement).toBe(ui.button("Add person"));

      await ui.click("Add person");
      await ui.setValue(ui.dialog().querySelector("input")!, member.display_name);
      await ui.click("Add person", ui.dialog());
      expect(saved.value?.notes).toEqual(profile.notes);
      expect(saved.value?.people).toEqual([
        ...profile.people, { person_id: expect.any(String), name: member.display_name, kind: "person", user_id: null },
      ]);
      expect(document.activeElement?.textContent).toBe(member.display_name);
      expect(ui.host.textContent).toContain("No account");
      expect(ui.host.textContent).toContain("No route");

      await ui.click("Set up account");
      expect(ui.dialog().textContent).toContain("No unlinked active accounts are available");
      await ui.click("Skip for now", ui.dialog());
      expect(saved.revision).toBe(5);

      accounts = [owner, member];
      await ui.render(<HouseholdPeopleSettings user="owner" isAdmin accountRevision={1} onManageAccounts={onManageAccounts}/>);
      expect(ui.host.querySelector("h2")?.textContent).toBe(member.display_name);
      await ui.click("Set up account");
      await ui.setValue(ui.dialog().querySelector("select")!, member.user_id);
      await ui.click("Link account", ui.dialog());
      expect(saved.value?.people.at(-1)?.user_id).toBe(member.user_id);
      expect(ui.host.textContent).toContain("Account linked");
      expect(ui.host.textContent).toContain("Unverified");
      expect(ui.host.textContent).not.toContain("Reachable");
      await ui.click("Manage contact routes");
      expect(onManageAccounts).toHaveBeenCalledWith(member.user_id);

      await ui.click("All people");
      expect(document.activeElement?.textContent).toContain(member.display_name);
      expect(daemonRequest.mock.calls.filter(([, input]) => input?.action === "read_profile")).toHaveLength(1);
    } finally {
      await ui.close();
    }
  });


  it("offers a retry when registered-account loading fails without inventing contact availability", async () => {
    let attempt = 0;
    daemonRequest.mockImplementation(async (method, parameters) => {
      if (method === "users") {
        if (++attempt === 1) throw new Error("fixtures are temporarily unavailable");
        return { users: [owner] };
      }
      if (parameters.action === "read_profile") return { status: "available", revision: 4, value: profile };
      throw new Error(method);
    });
    const ui = await mount();
    try {
      await ui.render(<HouseholdPeopleSettings user="owner" isAdmin onManageAccounts={() => {}} />);
      expect(ui.host.querySelector('[role="alert"]')?.textContent).toContain("Account directory could not be loaded");
      expect(ui.host.textContent).toContain("Contact status is unavailable");
      await ui.click("Retry accounts");
      expect(ui.host.querySelector('[role="alert"]')).toBeNull();
      expect(ui.host.textContent).toContain("No route");
    } finally {
      await ui.close();
    }
  });

  it("retains a relationship draft on failure and saves it with its explicit direction", async () => {
    const other = { person_id: "jo", name: member.display_name, kind: "person" as const, user_id: member.user_id };
    const current = { ...profile, people: [...profile.people, other] };
    let attempt = 0;
    daemonRequest.mockImplementation(async (method, parameters) => {
      if (method === "users") return { users: [owner, member] };
      if (parameters.action === "read_profile") return { status: "available", revision: 9, value: current };
      if (parameters.action === "save_profile") {
        if (++attempt === 1) throw new Error("Service unavailable");
        expect(parameters.profile.relationships).toEqual([{
          relationship_id: expect.any(String), subject_person_id: "paz", label: "daughter", object_person_id: "jo",
        }]);
        return { status: "saved", revision: 10, value: parameters.profile };
      }
      throw new Error(method);
    });
    const ui = await mount();
    try {
      await ui.render(<HouseholdPeopleSettings user="owner" isAdmin onManageAccounts={vi.fn()}/>);
      await ui.click(/Jo Ramos/);
      await ui.click("Add relationship");
      await ui.setValue(ui.dialog().querySelector("input")!, "daughter");
      await ui.click("Save relationship", ui.dialog());
      expect(ui.dialog().textContent).toContain("Your draft is still here");
      expect(ui.dialog().querySelector("input")?.value).toBe("daughter");
      await ui.click("Save relationship", ui.dialog());
      expect(ui.dialog()).toBeNull();
      expect(ui.host.textContent).toContain("Jo Ramos · daughter of Paz Ramos");
    } finally {
      await ui.close();
    }
  });

  it("loads only the scoped directory for a member and omits admin controls and contacts", async () => {
    daemonRequest.mockResolvedValue({ members: [owner, member] });
    const ui = await mount();
    try {
      await ui.render(<HouseholdPeopleSettings user="member" isAdmin={false} onManageAccounts={vi.fn()}/>);
      expect(daemonRequest.mock.calls).toEqual([["household_overview", { actor_user_id: "member" }]]);
      expect(ui.host.textContent).toContain(member.display_name);
      expect(ui.host.textContent).toContain("You");
      expect(ui.host.textContent).not.toContain("A route is configured");
      expect(ui.host.querySelector("button")).toBeNull();
    } finally {
      await ui.close();
    }
  });

  it("validates UTF-8 byte limits, retains a failed preference draft, then saves only for its actor", async () => {
    let attempt = 0;
    daemonRequest.mockImplementation(async (_method, parameters) => {
      if (parameters.action === "read_preferences") return { status: "available", revision: 2, value: initialPreferences };
      if (parameters.action === "save_preferences") {
        if (++attempt === 1) throw new Error("Service unavailable");
        return { status: "saved", revision: 3, value: parameters.preferences };
      }
      throw new Error(parameters.action);
    });
    const ui = await mount();
    try {
      await ui.render(<MemberPreferencesSettings user="member"/>);
      const name = ui.host.querySelector("input")!;
      const tooLong = "ñ".repeat(65);
      await ui.setValue(name, tooLong);
      expect(name.value).toBe(tooLong);
      expect(name.getAttribute("aria-invalid")).toBe("true");
      expect(ui.button("Save preferences").disabled).toBe(true);
      expect(ui.host.textContent).toContain("Use at most 128 bytes");

      await ui.setValue(name, "Joséphine");
      await ui.click("Save preferences");
      expect(ui.host.textContent).toContain("Your draft is still here");
      expect(name.value).toBe("Joséphine");
      await ui.click("Save preferences");
      expect(daemonRequest.mock.lastCall).toEqual(["desktop_household_context", {
        action: "save_preferences", user: "member", expected_revision: 2,
        preferences: { ...initialPreferences, address_name: "Joséphine" },
      }]);
      expect(ui.host.textContent).toContain("Preferences saved");
      expect(ui.host.querySelector("footer")?.textContent).toContain("Use in chat is unverified.");
    } finally {
      await ui.close();
    }
  });

  it("keeps earlier preferences read-only until an explicit actor-bound save", async () => {
    daemonRequest.mockImplementation(async (_method, parameters) => {
      if (parameters.action === "read_preferences") return { status: "available", revision: 3, value: initialPreferences };
      if (parameters.action === "preview_preferences") return {
        preference_revision: 3, source_revision: "before-7", conflicts: ["Earlier notes differ"],
        sources: [
          { origin: "workspace", name: "workspace", status: "populated", content: "Prefer shorter replies." },
          { origin: "legacy", name: "legacy", status: "populated", content: "Use metric units." },
        ],
      };
      if (parameters.action === "save_preferences") return { status: "saved", revision: 4, value: parameters.preferences };
      throw new Error(parameters.action);
    });
    const ui = await mount();
    try {
      await ui.render(<MemberPreferencesSettings user="member"/>);
      expect(daemonRequest.mock.calls).toEqual([["desktop_household_context", { action: "read_preferences", user: "member" }]]);
      await ui.click("Review earlier preferences");
      expect(ui.dialog().textContent).toContain("The earlier copies differ");
      expect(ui.dialog().textContent).toContain("Use metric units.");
      await ui.click("Copy Workspace text to draft", ui.dialog());
      expect(ui.host.querySelector("textarea")?.value).toBe("Prefer shorter replies.");
      expect(daemonRequest.mock.calls).toHaveLength(2);
      await ui.click("Save preferences");
      expect(daemonRequest.mock.lastCall).toEqual(["desktop_household_context", {
        action: "save_preferences", user: "member", source_revision: "before-7", expected_revision: 3,
        preferences: { ...initialPreferences, accessibility: "Prefer shorter replies." },
      }]);
    } finally {
      await ui.close();
    }
  });

  it("discards an earlier actor's pending read when the view changes identity", async () => {
    let resolveOwner!: (value: ContextRecord<MemberPreferences>) => void;
    daemonRequest.mockImplementation(async (_method, parameters) => {
      if (parameters.user === "owner") return new Promise(resolve => { resolveOwner = resolve; });
      return { status: "available", revision: 1, value: initialPreferences };
    });
    const ui = await mount();
    try {
      await ui.render(<MemberPreferencesSettings user="owner"/>);
      await ui.render(<MemberPreferencesSettings user="member"/>);
      await act(async () => resolveOwner({
        status: "available", revision: 7, value: { ...initialPreferences, address_name: "Private owner name" },
      }));
      expect(ui.host.querySelector("input")?.value).toBe(initialPreferences.address_name);
      expect(ui.host.textContent).not.toContain("Private owner name");
    } finally {
      await ui.close();
    }
  });
});

describe("Household member access", () => {
  it("reviews the registered member and Mac login before granting, then allows revocation", async () => {
    daemonRequest.mockImplementation(async (method, params) => {
      if (method === "users") return { users: [owner, member] };
      if (method === "desktop_household_context") return { status: "available", revision: 1, value: profile };
      if (params.action === "grant") return { status: "active", login: params.login, owner_login: "househost",
        expires_at: new Date(Date.now() + 3600000).toISOString() };
      return { status: "unavailable" };
    });
    const ui = await mount();
    try {
      await ui.render(<HouseholdPeopleSettings user="owner" isAdmin onManageAccounts={vi.fn()}/>);
      await ui.click(/Paz Ramos/);
      expect(ui.host.textContent).not.toContain("Desktop access on this Mac");
      await ui.click("All people");
      await ui.click(/Jo Ramos/);
      await ui.setValue(ui.host.querySelector("input")!, "jolocal");
      await ui.click("Review access");
      expect(ui.host.textContent).toContain("signed in as jolocal");
      expect(document.activeElement).toBe(ui.button("Go back"));
      await ui.click("Go back");
      expect(document.activeElement).toBe(ui.host.querySelector("input"));
      expect(ui.host.querySelector("input")?.value).toBe("jolocal");
      await ui.click("Review access");
      expect(document.activeElement).toBe(ui.button("Go back"));
      expect(daemonRequest.mock.lastCall).toEqual(["desktop_member_access", { action: "status", user: "owner", member: "member" }]);
      await ui.click("Grant access");
      expect(daemonRequest.mock.lastCall).toEqual(["desktop_member_access", {
        action: "grant", user: "owner", member: "member", login: "jolocal",
      }]);
      expect(ui.host.textContent).toContain("househost");
      await ui.click("Revoke access");
      expect(daemonRequest.mock.lastCall).toEqual(["desktop_member_access", { action: "revoke", user: "owner", member: "member" }]);
      expect(ui.host.textContent).toContain("Access is off");
    } finally {
      await ui.close();
    }
  });

  it("explains why a public database folder prevents a grant", async () => {
    daemonRequest.mockImplementation(async (method, params) => {
      if (method === "users") return { users: [owner, member] };
      if (method === "desktop_household_context") return { status: "available", revision: 1, value: profile };
      if (params.action === "grant") throw new Error("PermissionError: member_private_storage_required");
      return { status: "unavailable" };
    });
    const ui = await mount();
    try {
      await ui.render(<HouseholdPeopleSettings user="owner" isAdmin onManageAccounts={vi.fn()}/>);
      await ui.click(/Jo Ramos/);
      await ui.setValue(ui.host.querySelector("input")!, "jolocal");
      await ui.click("Review access");
      await ui.click("Grant access");
      expect(ui.host.textContent).toContain("requires a private database folder");
      expect(ui.host.textContent).toContain("Access is off");
      expect(ui.host.querySelector("input")?.value).toBe("jolocal");
    } finally {
      await ui.close();
    }
  });

  const connect = async (ui: Awaited<ReturnType<typeof mount>>) => {
    await ui.setValue(ui.host.querySelector("input")!, "househost");
    await ui.click("Connect");
  };
  const identity = { user: "member", session: "member-session" };
  const session = () => ({ ...identity, display_name: member.display_name, expires_at: new Date(Date.now() + 3600000).toISOString() });
  const responder = async (command: string, { method, params }: {method: string; params: Record<string, unknown>}) => {
    if (command !== "member_request") throw new Error("Wrong entry point");
    if (method === "member_open") return session();
    if (method === "member_context") {
      if (params.action === "read_preferences") return { status: "available", revision: 1, value: initialPreferences };
      if (params.action === "save_preferences") return { status: "saved", revision: 2, value: params.preferences };
      if (params.action === "preview_preferences") return { preference_revision: 1, source_revision: "abc", sources: [], conflicts: [] };
    }
    if (method === "member_ask") return { answer: "Private answer for Jo" };
    if (method === "member_status") return { status: "active" };
    if (method === "member_close") return { status: "closed" };
    throw new Error("Unexpected method");
  };

  it("keeps sign-in, own preferences, answers and sign-out on the restricted transport", async () => {
    const ui = await mount();
    const local = vi.fn();
    invoke.mockRejectedValueOnce("member_access_unavailable").mockImplementation(responder);
    try {
      await ui.render(<MemberDesktop onLocal={local}/>);
      await connect(ui);
      expect(ui.host.textContent).toContain("Member access is unavailable");
      expect(local).not.toHaveBeenCalled();
      await ui.click("Connect");
      expect(ui.host.textContent).toContain(member.display_name);
      expect(ui.host.textContent).not.toContain("Manage accounts");
      expect(invoke.mock.lastCall).toEqual(["member_request", { login: "househost", method: "member_context",
        params: { ...identity, action: "read_preferences" } }]);
      await ui.click("Review earlier preferences");
      expect(invoke.mock.lastCall?.[1].params).toEqual({ ...identity, action: "preview_preferences" });
      await ui.click("Done");
      await ui.setValue(ui.host.querySelector("input")!, "Josie");
      invoke.mockRejectedValueOnce("household_context_revision_conflict");
      await ui.click("Save preferences");
      expect(ui.host.textContent).toContain("Review the latest version");
      await ui.click("Reload saved preferences");
      expect(ui.host.querySelector("input")!.value).toBe("Josie");
      await ui.click("Save preferences");
      expect(invoke.mock.lastCall?.[1].params).toEqual({ ...identity, action: "save_preferences",
        preferences: { ...initialPreferences, address_name: "Josie" }, expected_revision: 1 });
      await ui.setValue(ui.host.querySelector("textarea")!, "Who lives here?");
      invoke.mockRejectedValueOnce("member_answer_unavailable");
      await ui.click("Ask Alphonse");
      expect(ui.host.textContent).toContain("Your question is still here");
      await ui.click("Ask Alphonse");
      expect(invoke.mock.lastCall).toEqual(["member_request", { login: "househost", method: "member_ask",
        params: { ...identity, prompt: "Who lives here?" } }]);
      expect(ui.host.textContent).toContain("Private answer for Jo");
      await ui.click("Sign out");
      expect(invoke.mock.lastCall?.[1]).toEqual({ login: "househost", method: "member_close", params: identity });
      expect(ui.host.textContent).not.toContain(member.display_name);
      expect(ui.host.textContent).not.toContain("Private answer for Jo");
      expect(ui.host.textContent).toContain("Join a household");
      expect(local).not.toHaveBeenCalled();
      expect(daemonRequest).not.toHaveBeenCalled();
    } finally {
      await ui.close();
    }
  });

  it("discards an earlier session’s late answer even after another member connects", async () => {
    const ui = await mount();
    let settle!: (response: {answer: string}) => void;
    invoke.mockImplementation(responder);
    try {
      await ui.render(<MemberDesktop onLocal={vi.fn()}/>);
      await connect(ui);
      await ui.setValue(ui.host.querySelector("textarea")!, "My question");
      invoke.mockImplementationOnce(() => new Promise(resolve => { settle = resolve; }));
      await ui.click("Ask Alphonse");
      await ui.click("Sign out");
      invoke.mockResolvedValueOnce({ ...session(), session: "different-session", user: "new-member", display_name: "New person" })
        .mockResolvedValueOnce({ status: "missing", revision: 0, value: null });
      await connect(ui);
      await act(async () => settle({ answer: "Private answer for Jo" }));
      expect(ui.host.textContent).toContain("New person");
      expect(ui.host.textContent).not.toContain("Private answer for Jo");
      expect(ui.host.querySelector("input")!.value).toBe("");
      expect(daemonRequest).not.toHaveBeenCalled();
    } finally {
      await ui.close();
    }
  });

  it.each(["revocation", "expiry"])("clears private state on %s without switching to local access", async reason => {
    vi.useFakeTimers();
    const ui = await mount();
    const local = vi.fn();
    invoke.mockImplementation(responder);
    try {
      await ui.render(<MemberDesktop onLocal={local}/>);
      if (reason === "expiry") invoke.mockResolvedValueOnce({ ...session(), expires_at: new Date(Date.now() + 1000).toISOString() });
      await connect(ui);
      await ui.setValue(ui.host.querySelector("textarea")!, "My question");
      await ui.click("Ask Alphonse");
      expect(ui.host.textContent).toContain("Private answer for Jo");
      if (reason === "revocation") invoke.mockRejectedValueOnce("member_access_unavailable");
      await act(async () => { await vi.advanceTimersByTimeAsync(5000); });
      expect(ui.host.textContent).toContain("Your session ended");
      expect(ui.host.textContent).not.toContain("Private answer for Jo");
      expect(ui.host.textContent).not.toContain(member.display_name);
      expect(local).not.toHaveBeenCalled();
      expect(daemonRequest).not.toHaveBeenCalled();
    } finally {
      await ui.close();
    }
  });
});
