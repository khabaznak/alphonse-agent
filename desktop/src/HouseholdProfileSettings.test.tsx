// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { HouseholdProfileSettings } from "./HouseholdProfileSettings";
import {
  previewHouseholdRecovery, readHouseholdAvailability, readHouseholdProfile, saveHouseholdProfile,
  type HouseholdProfile, type RecoveryPreview,
} from "./householdContextApi";

vi.mock("./householdContextApi", () => ({
  INTERACTION_DEFAULTS_MAX_BYTES: 1024,
  previewHouseholdRecovery: vi.fn(),
  readHouseholdAvailability: vi.fn(),
  readHouseholdProfile: vi.fn(),
  saveHouseholdProfile: vi.fn(),
}));

const read = vi.mocked(readHouseholdProfile);
const save = vi.mocked(saveHouseholdProfile);
const preview = vi.mocked(previewHouseholdRecovery);
const availability = vi.mocked(readHouseholdAvailability);

const initial: HouseholdProfile = {
  interaction_defaults: "Ask before contacting someone.",
  notes: [],
  people: [
    { person_id: "mara", name: "Mara", kind: "person", user_id: "owner" },
    { person_id: "rae", name: "Rae", kind: "person", user_id: null },
  ],
  relationships: [],
};
const earlier: RecoveryPreview = {
  household_revision: 3,
  source_revision: "original",
  sources: [
    { origin: "legacy", name: "GlobalContext.md", status: "populated", content: "# Earlier notes\n\nKeep the original.\n" },
    { origin: "workspace", name: "CoreContext.md", status: "unavailable", content: null },
  ],
  conflicts: [],
};

let element: HTMLDivElement;
let root: Root;

beforeEach(() => {
  vi.resetAllMocks();
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  element = document.body.appendChild(document.createElement("div"));
  root = createRoot(element);
  read.mockResolvedValue({ status: "available", revision: 3, value: initial });
  preview.mockResolvedValue({ ...earlier, sources: [] });
});

afterEach(async () => {
  await act(async () => root.unmount());
  element.remove();
  vi.unstubAllGlobals();
});

async function mount() {
  await act(async () => root.render(<HouseholdProfileSettings user="owner" />));
}

function field<T extends HTMLElement>(selector: string, name: string): T {
  const found = [...element.querySelectorAll<T>(selector)].find(node => node.textContent?.trim() === name);
  if (!found) throw new Error("Missing " + name);
  return found;
}

async function click(name: string) {
  const button = field<HTMLButtonElement>("button", name);
  await act(async () => { button.focus(); button.click(); });
  return button;
}

async function enter(control: HTMLTextAreaElement | HTMLInputElement | HTMLSelectElement, value: string) {
  await act(async () => {
    Object.getOwnPropertyDescriptor(Object.getPrototypeOf(control), "value")?.set?.call(control, value);
    control.dispatchEvent(new Event(control instanceof HTMLSelectElement ? "change" : "input", { bubbles: true }));
  });
}

describe("Household profile settings", () => {
  it("keeps failed profile loads distinct from an empty profile and retries", async () => {
    read.mockRejectedValueOnce(new Error("unavailable"));
    await mount();
    expect(element.textContent).toContain("Household profile couldn’t load");
    expect(element.querySelector("textarea")).toBeNull();
    await click("Retry load");
    expect(read).toHaveBeenCalledTimes(2);
    expect(element.querySelector("textarea")?.value).toBe(initial.interaction_defaults);
  });

  it("enforces the text byte budget, preserves a failed draft, and checks the saved revision", async () => {
    await mount();
    const guidance = element.querySelector("textarea")!;
    const tooLong = "🌵".repeat(257);
    await enter(guidance, tooLong);
    expect(element.querySelector("output")?.value).toBe("1028 / 1024 bytes");
    await click("Save profile");
    expect(save).not.toHaveBeenCalled();
    expect(document.activeElement).toBe(guidance);
    expect(guidance.value).toBe(tooLong);

    const draft = { ...initial, interaction_defaults: "Confirm first." };
    save.mockRejectedValueOnce(new Error("offline"));
    save.mockResolvedValueOnce({ status: "saved", revision: 4, value: draft });
    await enter(guidance, draft.interaction_defaults);
    await click("Save profile");
    expect(element.textContent).toContain("Changes couldn’t be saved");
    expect(guidance.value).toBe(draft.interaction_defaults);
    await click("Retry save");
    expect(save).toHaveBeenLastCalledWith("owner", draft, 3, undefined);
    expect(element.textContent).toContain("Saved · Availability not checked");
    availability.mockResolvedValueOnce({ status: "unverified" }).mockResolvedValueOnce({ status: "verified" });
    await click("Check availability");
    expect(element.textContent).toContain("Use in a conversation hasn’t been verified");
    expect(element.textContent).toContain("Send a new message, then check again.");
    await click("Check availability");
    expect(element.textContent).toContain("Supplied to a conversation");
    expect(availability.mock.calls).toEqual([["owner", 4], ["owner", 4]]);
  });

  it("copies only selected recovery text into lookup notes and keeps the draft on a stale source revision", async () => {
    preview.mockResolvedValue(earlier);
    await mount();
    await click("Review earlier profile");
    expect(document.activeElement?.textContent).toBe("Review earlier profile");
    expect(element.textContent).toContain("Copy unavailable");
    const review = field<HTMLButtonElement>("button", "Review earlier profile");
    await act(async () => element.querySelector("dialog")!.dispatchEvent(new Event("cancel", { cancelable: true })));
    expect(element.querySelector("dialog")).toBeNull();
    expect(document.activeElement).toBe(review);

    await click("Review earlier profile");
    await act(async () => element.querySelector<HTMLInputElement>("dialog input[type=checkbox]")!.click());
    await click("Apply to draft");
    expect(document.activeElement).toBe(review);
    expect(save).not.toHaveBeenCalled();
    expect(element.querySelector("textarea")?.value).toBe(initial.interaction_defaults);
    expect([...element.querySelectorAll("textarea")].map(node => node.value)).toContain(earlier.sources[0].content);
    save.mockRejectedValueOnce(new Error("household_context_sources_changed"));
    await click("Save profile");
    expect(save.mock.calls[0][0]).toBe("owner");
    expect(save.mock.calls[0][2]).toBe(3);
    expect(save.mock.calls[0][3]).toBe("original");
    expect(save.mock.calls[0][1].notes).toEqual([expect.objectContaining({ content: earlier.sources[0].content })]);
    expect(element.textContent).toContain("Earlier profiles changed since review");
    expect([...element.querySelectorAll("textarea")].map(node => node.value)).toContain(earlier.sources[0].content);
  });

  it("combines a draft with current independent edits before retrying a stale saved revision", async () => {
    await mount();
    const fresh = { ...initial, notes: [{ title: "Routine", content: "Recent change" }],
      people: [...initial.people, { person_id: "jo", name: "Jo", kind: "person" as const, user_id: null }] };
    read.mockResolvedValueOnce({ status: "available", revision: 4, value: fresh });
    save.mockRejectedValueOnce(new Error("household_context_revision_conflict"));
    await enter(element.querySelector("textarea")!, "Keep reminders short.");
    await click("Save profile");
    await click("Review current settings");
    expect(element.textContent).toContain("Your edits can be combined");
    await click("Apply to draft");
    const reconciled = { ...fresh, interaction_defaults: "Keep reminders short." };
    save.mockResolvedValueOnce({ status: "saved", revision: 5, value: reconciled });
    await click("Save profile");
    expect(save).toHaveBeenLastCalledWith("owner", reconciled, 4, undefined);
  });

  it("saves the explicit direction of an edited relationship", async () => {
    await mount();
    await click("Add relationship");
    const [person, relative] = element.querySelectorAll<HTMLSelectElement>("dialog select");
    await enter(person, "rae");
    await enter(element.querySelector<HTMLInputElement>("dialog input")!, "a cousin");
    await enter(relative, "mara");
    await click("Apply to draft");
    expect(element.textContent).toContain("Rae is a cousin of Mara");
    save.mockImplementationOnce(async (_, value) => ({ status: "saved", value, revision: 4 }));
    await click("Save profile");
    expect(save.mock.calls[0][1].relationships).toEqual([
      { relationship_id: expect.any(String), subject_person_id: "mara", label: "a cousin", object_person_id: "rae" },
    ]);
  });

  it("refreshes people on return without replacing a dirty draft", async () => {
    await mount();
    const newer = { ...initial, people: initial.people.slice(0, 1) };
    read.mockResolvedValueOnce({ status: "available", revision: 4, value: newer });
    const visibility = async (active: boolean) => {
      await act(async () => root.render(<HouseholdProfileSettings user="owner" active={active} />));
    };
    await visibility(false);
    await visibility(true);
    expect(read).toHaveBeenCalledTimes(2);
    expect(field<HTMLButtonElement>("button", "Add relationship").disabled).toBe(true);
    await enter(element.querySelector("textarea")!, "Draft to keep.");
    await visibility(false);
    await visibility(true);
    expect(read).toHaveBeenCalledTimes(2);
    expect(element.querySelector("textarea")?.value).toBe("Draft to keep.");
  });

  it("reports recovery load failure and allows retry while keeping the current profile", async () => {
    preview.mockRejectedValueOnce(new Error("unavailable"));
    preview.mockResolvedValueOnce(earlier);
    await mount();
    expect(element.textContent).toContain("Earlier profiles couldn’t be checked");
    expect(element.querySelector("textarea")?.value).toBe(initial.interaction_defaults);
    await click("Retry recovery");
    expect(element.querySelector("dialog")?.textContent).toContain("Choose what to copy into household notes");
  });
});
