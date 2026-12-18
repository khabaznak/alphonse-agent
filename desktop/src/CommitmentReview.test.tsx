// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { CommitmentBanner, CommitmentPanel, type Commitment, type Inventory, useCommitments } from "./CommitmentReview";

const request = vi.hoisted(() => vi.fn());
vi.mock("./api", () => ({ daemonRequest: request }));
(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const item: Commitment = {
  id: "1".repeat(64), version: "2".repeat(64), kind: "notice", title: "Earlier sign-in",
  channel: "Legacy", last_event: "created", last_event_at: "2026-12-01T18:00:00Z", due_at: null,
  timezone: null, reason: "retired_route", state: "legacy", impact: "history", actions: ["archive"],
  schedule_id: null, private_review_eligible: false, attempts: 0, replacement: null,
};
const initial: Inventory = { items: [item], history: [], counts: { legacy: 1, uncertain: 0, pending: 0, due: 0, resolved: 0 } };
const archived = { id: item.id, title: item.title, status: "archived", action: "archive", resolved_at: "2026-12-18T12:00:00Z" };
const changed = vi.fn();

function Fixture({ owner }: { owner: string }) {
  const review = useCommitments(owner);
  return owner ? <>
    <CommitmentBanner review={review} open={() => {}} />
    <CommitmentPanel key={owner} review={review} onChanged={changed} />
  </> : null;
}

describe("private commitment review", () => {
  let root: Root;
  let el: HTMLDivElement;
  beforeEach(() => {
    el = document.createElement("div");
    document.body.appendChild(el);
    root = createRoot(el);
    request.mockReset();
    changed.mockClear();
  });
  afterEach(async () => {
    await act(async () => root.unmount());
    el.remove();
  });
  const mount = async (owner = "first") => act(async () => root.render(<Fixture owner={owner} />));
  const button = (label: string) => [...el.querySelectorAll("button")].find(node => node.textContent?.includes(label))!;
  const click = async (label: string) => act(async () => button(label).click());
  const preview = async () => { await mount(); await click(item.title); await click("Preview archive"); };

  it("keeps history quiet, previews without effects and requires independent readback for success", async () => {
    request.mockResolvedValueOnce(initial).mockResolvedValueOnce(archived).mockResolvedValueOnce({
      items: [], counts: { ...initial.counts, legacy: 0, resolved: 1 }, history: [archived],
    });
    await preview();
    expect(el.querySelector(".cr-warning")).toBeNull();
    expect(el.textContent).toContain("Earlier delivery is unconfirmed");
    expect(request).toHaveBeenCalledTimes(1);
    await click("Leave unchanged");
    await click(item.title);
    await click("Preview archive");
    const confirm = button("Archive without sending");
    await act(async () => { confirm.click(); confirm.click(); });
    expect(request.mock.calls.map(([name]) => name)).toEqual(["owner_commitment_review", "owner_commitment_resolve", "owner_commitment_review"]);
    expect(request.mock.calls[1][1]).toEqual({ id: item.id, version: item.version, action: "archive", request_id: expect.stringMatching(/^[a-f0-9]{32}$/) });
    expect(el.textContent).toContain("Archived without sending");
    expect(el.textContent).toContain("1 resolved");
    expect(changed).toHaveBeenCalledOnce();
  });

  it("does not trust a reply if the record is still pending", async () => {
    request.mockResolvedValueOnce(initial).mockResolvedValueOnce(archived).mockResolvedValueOnce(initial);
    await preview();
    await click("Archive without sending");
    expect(el.textContent).toContain("couldn’t be verified");
    expect(el.textContent).not.toContain("Archived without sending");
  });

  it("withdraws a stale preview and withholds inaccessible items", async () => {
    request.mockResolvedValueOnce(initial).mockResolvedValueOnce({ ...initial, items: [{ ...item, version: "3".repeat(64) }] })
      .mockRejectedValueOnce(new Error("private server error"));
    await preview();
    await act(async () => { window.dispatchEvent(new Event("focus")); });
    expect(el.textContent).toContain("has changed");
    expect(button("Archive without sending")).toBeUndefined();
    await click("Refresh review");
    expect(el.textContent).toContain("owner access");
    expect(el.textContent).not.toContain(item.title);
    expect(el.textContent).not.toContain("private server error");
  });

  it("shows only one risk warning and offers no action for an ambiguous record", async () => {
    request.mockResolvedValueOnce({ ...initial, items: [item,
      { ...item, id: "3".repeat(64), title: "Unknown", impact: "at_risk", reason: "unverified_recipient", actions: [] },
      { ...item, id: "4".repeat(64), impact: "missed", private_review_eligible: true },
      { ...item, id: "5".repeat(64), impact: "at_risk", reason: "delivery_unknown" },
      { ...item, id: "6".repeat(64), impact: "at_risk", reason: "provider_accepted", actions: [] },
    ] });
    await mount();
    expect(el.querySelectorAll(".cr-warning")).toHaveLength(1);
    expect(el.textContent).toContain("2 commitments");
    await click("Unknown");
    expect(el.textContent).toContain("withheld");
    expect(button("Preview")).toBeUndefined();
    await mount("");
    expect(el.textContent).toEqual("");
  });

  it("discards late reports on owner or daemon change", async () => {
    let release!: (inventory: Inventory) => void;
    request.mockReturnValueOnce(new Promise<Inventory>(resolve => { release = resolve; }))
      .mockResolvedValueOnce({ ...initial, items: [] });
    await mount();
    await mount("second");
    await act(async () => release(initial));
    expect(el.textContent).toContain("No schedules or notices");
    expect(el.textContent).not.toContain(item.title);
  });
});
