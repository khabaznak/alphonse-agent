// @vitest-environment jsdom
import { act } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, describe, expect, it, vi } from "vitest";
import { SkillsWorkspace } from "./App";
import * as api from "./api";
import { calendarAccess, starterGuide } from "./SkillDiscovery";
import type { Catalog } from "./integrationManagement";

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
afterEach(() => { vi.restoreAllMocks(); });

const owner = "owner";
const calendar = {
  id: "skill:family-calendar", title: "family-calendar", bundled: true,
  description: "Package description", instructions: "Package instructions",
  files: [], bindings: [], lifecycle: { kind: "bundled" },
};
function catalog(...capabilities: string[]): Catalog {
  return {
    actor_user_id: owner, owner_google_setup_only: true, members: [], bindings: [], skills: [], sources: [], projects: [],
    providers: [{ provider: "google", capabilities: ["calendar_read", "calendar_write"] }],
    connections: capabilities.map(id => ({
      connection_id: id, provider: "google", display_name: "Personal calendar", capabilities: [id], revision: 1,
      status: "connected", health_code: "healthy", credential_health: "available", access_token_status: "current",
    })),
    grants: capabilities.map(id => ({
      connection_id: id, grant_id: "grant-" + id, grantor_user_id: owner, beneficiary_user_id: owner,
      project_id: null, recipient_user_ids: [owner], resources: ["private@fixture.invalid"], operations: [id],
      expires_at: "2099-01-01T00:00:00Z", revoked_at: "", revision: 1,
    })),
  };
}

describe("starter skill discovery", () => {
  it("uses the shipped examples only with confirmed bundled provenance", () => {
    expect(starterGuide(calendar)?.title).toBe("Family calendar");
    expect(starterGuide({ ...calendar, bundled: false })).toBeUndefined();
    expect(starterGuide({ id: calendar.id })).toBeUndefined();
    expect(starterGuide({ id: "skill:unknown", bundled: true })).toBeUndefined();
    const authoring = starterGuide({ id: "skill:skill-authoring", bundled: true });
    expect(authoring?.available).toBe("Ready to draft");
    expect(authoring?.scope).toContain("an administrator uses Manage packages");
  });

  it("separates connections, current grants, expiration and account health", () => {
    expect(calendarAccess(catalog(), owner).summary).toBe("Set up Calendar");
    expect(calendarAccess(catalog("calendar_read"), owner).summary).toBe("Read access only");
    const data = catalog("calendar_read", "calendar_write");
    expect(calendarAccess(data, owner)).toMatchObject({
      summary: "Read & edit grants saved", edit: "Grant saved · Account match unverified",
    });
    data.grants[1].resources = ["different@fixture.invalid"];
    expect(calendarAccess(data, owner).summary).toBe("Review calendar choices");
    data.grants[1].expires_at = "2000-01-01T00:00:00Z";
    expect(calendarAccess(data, owner).edit).toBe("Grant expired");
    data.grants.pop();
    expect(calendarAccess(data, owner).edit).toBe("Grant access");
    data.connections[0].credential_health = "absent";
    expect(calendarAccess(data, owner).read).toBe("Check connection");
  });

  it("uses no other member’s grants, even across a session mismatch", () => {
    const data = catalog("calendar_read", "calendar_write");
    const unavailable = { summary: "Settings unavailable", read: "Unknown", edit: "Unknown" };
    expect(calendarAccess(data, "someone-else")).toEqual(unavailable);
    expect(calendarAccess(null, owner)).toEqual(unavailable);
    data.grants[0].beneficiary_user_id = "someone-else";
    data.grants[1].recipient_user_ids.push("someone-else");
    expect(calendarAccess(data, owner)).toMatchObject({ read: "Grant access", edit: "Grant access" });
  });

  it("opens Usage, routes the two settings actions separately and supports keyboard tabs", async () => {
    const request = vi.spyOn(api, "daemonRequest").mockImplementation(async method => {
      if (method === "skills_overview" || method === "skills") return { skills: [calendar] };
      if (method === "optional_management") return catalog("calendar_read");
      return {};
    });
    const onCalendar = vi.fn();
    const fixture = document.body.appendChild(document.createElement("div"));
    const root = createRoot(fixture);
    const button = (label: string) => [...fixture.querySelectorAll("button")].find(item => item.textContent === label)!;
    try {
      await act(async () => root.render(<SkillsWorkspace user={owner} initialSkillId={calendar.id} onCalendar={onCalendar} />));
      expect(document.activeElement).toBe(button("Usage"));
      expect(fixture.textContent).toContain("Use the family-calendar skill");
      expect(fixture.textContent).toContain("private Desktop conversation");
      expect(fixture.textContent).toContain("Reading · Access granted");
      expect(fixture.textContent).toContain("Editing · Connect account");
      expect(fixture.textContent).toContain("saved settings");
      expect(fixture.textContent).not.toContain("private@fixture.invalid");
      expect(request).toHaveBeenCalledWith("optional_management", { action: "catalog", values: {} });
      button("Open Google Calendar settings").click();
      button("Open Google Calendar editing").click();
      expect(onCalendar.mock.calls).toEqual([["calendar_read"], ["calendar_write"]]);
      for (const [key, label] of [["ArrowRight", "Package"], ["ArrowRight", "Appearance"], ["End", "Files"], ["Home", "Usage"]]) {
        await act(async () => { document.activeElement!.dispatchEvent(new KeyboardEvent("keydown", { key, bubbles: true })); });
        expect(document.activeElement).toBe(button(label));
        expect(button(label).getAttribute("aria-selected")).toBe("true");
        expect(document.getElementById(button(label).getAttribute("aria-controls")!)?.hidden).toBe(false);
      }
    } finally {
      await act(async () => root.unmount());
      fixture.remove();
    }
  });
});
