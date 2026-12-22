// @vitest-environment jsdom
import { act } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { OwnerComposerMessages } from "./OwnerComposerMessages";
import { OwnerFollowups } from "./OwnerFollowups";
import { OwnerSavedDrafts, type OwnerSavedDraft } from "./OwnerSavedDrafts";
import { OwnerSteering } from "./OwnerSteering";

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
const containers: HTMLElement[] = [];
afterEach(() => { containers.forEach(c => c.remove()); containers.length = 0; });

function mount() {
  const container = document.createElement("div"); document.body.appendChild(container); containers.push(container);
  return { container, root: createRoot(container) };
}

describe("interactive follow-up controls", () => {
  it("requires checking a recovered unresolved submission before deletion or restoration", async () => {
    const { container, root } = mount();
    const check = vi.fn(), restore = vi.fn(), remove = vi.fn();
    const saved: OwnerSavedDraft = {id: "a".repeat(32), active_message_id: "b".repeat(32), prompt: "Add apples", resolution: "unresolved"};
    const render = (item: OwnerSavedDraft, prompt = "") => <OwnerSavedDrafts items={[item]} prompt={prompt} onCheck={check} onRestore={restore} onDelete={remove} />;
    await act(async () => root.render(render(saved)));
    expect(container.textContent).toContain("Submission needs checking");
    expect([...container.querySelectorAll("button")].map(b => b.textContent)).toEqual(["Check submission"]);
    await act(async () => container.querySelector("button")!.click());
    expect(check).toHaveBeenCalledExactlyOnceWith(saved);
    await act(async () => root.render(render({...saved, resolution: "not_submitted"}, "existing draft")));
    const buttons = [...container.querySelectorAll("button")];
    expect(buttons[0].disabled).toBe(true);
    await act(async () => buttons[1].click());
    expect(remove).toHaveBeenCalledOnce();
    expect(restore).not.toHaveBeenCalled();
    await act(async () => root.unmount());
  });

  it("only offers removal for a held follow-up", async () => {
    const {container, root} = mount();
    const remove = vi.fn();
    await act(async () => root.render(<OwnerFollowups items={[
      {id: "first", prompt: "Add apples", status: "queued", can_remove: true},
      {id: "second", prompt: "Make them green", status: "released", can_remove: false},
    ]} onRemove={remove} />));
    expect(container.textContent).toContain("Waiting");
    expect(container.textContent).toContain("Processing");
    expect(container.querySelectorAll("button")).toHaveLength(1);
    await act(async () => container.querySelector("button")!.click());
    expect(remove).toHaveBeenCalledExactlyOnceWith("first");
    await act(async () => root.unmount());
  });
  it("only offers steering removal when the daemon marks it safe", async () => {
    const {container, root} = mount();
    const remove = vi.fn();
    await act(async () => root.render(<OwnerSteering items={[
      {id: "busy", prompt: "Use green apples", status: "accepted", can_remove: false, remove_blocked_reason: "dependent_followups"},
      {id: "done", prompt: "Use pears", status: "included_in_planning", can_remove: true},
    ]} onRemove={remove} />));
    expect(container.textContent).toContain("Included in planning");
    expect(container.textContent).toContain("Kept for dependent follow-ups.");
    expect(container.querySelectorAll("button")).toHaveLength(1);
    await act(async () => container.querySelector("button")!.click());
    expect(remove).toHaveBeenCalledExactlyOnceWith("done");
    await act(async () => root.unmount());
  });

});

describe("owner message history", () => {
  const previous = {id: "a".repeat(32), prompt: "Add pears", status: "completed" as const, can_remove: false};
  const steer = {id: "b".repeat(32), prompt: "Use green apples", status: "included_in_planning",
    request_active: false, request_status: "unavailable", can_remove: false, remove_blocked_reason: "dependent_followups"};
  const pending = {id: "c".repeat(32), prompt: "Include a card", status: "needs_attention" as const, can_remove: false,
    request_status: "started_unconfirmed"};
  const controls = {prompt: "", user: "fixture", drafts: [], steering: [], followups: [],
    onCheck: vi.fn(), onDelete: vi.fn(), onRestore: vi.fn(), onRemoveUpdate: vi.fn(), onRemoveFollowup: vi.fn()};
  const button = (container: HTMLElement, name: string) => [...container.querySelectorAll("button")].find(b => b.textContent === name);
  const storage = new Map<string, string>();
  beforeEach(() => {
    storage.clear();
    Object.defineProperty(window, "localStorage", {configurable: true, value: {
      getItem: (key: string) => storage.get(key) ?? null,
      setItem: (key: string, value: string) => storage.set(key, value),
    }});
  });
  afterEach(() => vi.restoreAllMocks());

  it("collapses finished work including protected updates after restart and leaves active work visible", async () => {
    const {container, root} = mount();
    await act(async () => root.render(<OwnerComposerMessages {...controls}
      drafts={[{id: previous.id, active_message_id: "e".repeat(32), prompt: previous.prompt, resolution: "submitted"}]}
      steering={[steer, {...steer, id: "other", request_active: true, request_status: "pending", prompt: "Use red apples"}]}
      followups={[previous, {...pending, status: "queued", can_remove: true}]} />));
    const history = container.querySelector("details")!;
    expect(history.open).toBe(false);
    expect(history.querySelector("summary")?.textContent).toBe("Message history · 3 entries");
    expect(history.textContent).toContain("Use green apples");
    expect(history.textContent).toContain("Add pears");
    expect(history.textContent).toContain("Delete saved draft");
    expect(history.textContent).not.toContain("Include a card");
    expect(history.textContent).not.toContain("Use red apples");
    expect(container.textContent).toContain("Use red apples");
    expect(button(container, "Remove update")).toBeUndefined();
    expect(button(container, "Move to history")).toBeUndefined();
    await act(async () => button(container, "Remove")!.click());
    expect(controls.onRemoveFollowup).toHaveBeenCalledExactlyOnceWith(pending.id);
    await act(async () => root.unmount());
  });

  it("remembers a warning per owner and risk, and allows undo without changing work", async () => {
    const {container, root} = mount();
    const render = async (user: string, item = pending) =>
      act(async () => root.render(<OwnerComposerMessages {...controls} user={user} followups={[item]} />));
    await render("Jo");
    await act(async () => button(container, "Move to history")!.click());
    expect(container.querySelector("details")!.open).toBe(false);
    expect(container.querySelector("summary")?.textContent).toBe("Message history · 1 entry");
    expect(container.querySelector("details")!.textContent).toContain("I can’t confirm the outcome.");
    expect(JSON.stringify([...storage])).not.toContain(pending.prompt);
    await render("Sam");
    expect(button(container, "Show again")).toBeUndefined();
    await render("Jo");
    expect(button(container, "Show again")).toBeTruthy();
    await render("Jo", {...pending, request_status: "failed"});
    expect(button(container, "Move to history")).toBeTruthy();
    await render("Jo");
    await act(async () => container.querySelector("summary")!.click());
    await act(async () => button(container, "Show again")!.click());
    expect(container.querySelector("details")).toBeNull();
    expect(button(container, "Move to history")).toBeTruthy();
    expect(controls.onDelete).not.toHaveBeenCalled();
    expect(controls.onCheck).not.toHaveBeenCalled();
    expect(controls.onRemoveUpdate).not.toHaveBeenCalled();
    await act(async () => root.unmount());
  });

  it("keeps held messages removable and reports when the device cannot save review", async () => {
    const {container, root} = mount();
    vi.spyOn(window.localStorage, "setItem").mockImplementationOnce(() => { throw new Error("storage blocked"); });
    await act(async () => root.render(<OwnerComposerMessages {...controls}
      followups={[{...pending, can_remove: true, predecessor_message_id: previous.id}]} />));
    await act(async () => button(container, "Move to history")!.click());
    expect(container.querySelector('[role="alert"]')?.textContent).toContain("Try again");
    expect(container.querySelector("details")).toBeNull();
    await act(async () => button(container, "Move to history")!.click());
    expect(container.querySelector('[role="alert"]')).toBeNull();
    expect(container.querySelector("details")!.textContent).toContain("Still queued.");
    expect(button(container, "Remove")).toBeTruthy();
    await act(async () => root.unmount());
  });
});
