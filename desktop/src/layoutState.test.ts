import { describe, expect, it } from "vitest";
import { avatarState, avatarStateLabel, capdActivityLabel, canOpenSettingsSection, isCurrentDesktopAdmin, projectKey, SETTINGS_SECTIONS } from "./layoutState";

describe("Desktop layout state helpers", () => {
  it("maps CAPD activity into compact node labels", () => {
    expect(capdActivityLabel({ phase: "check", label: "" })).toBe("checking");
    expect(capdActivityLabel({ phase: "decide", label: "" })).toBe("planning");
    expect(capdActivityLabel({ phase: "tool", label: "" })).toBe("doing");
    expect(capdActivityLabel({ phase: "act", label: "" })).toBe("acting");
  });

  it("resolves avatar states with connection and error precedence", () => {
    expect(avatarState(false, "", "planning")).toBe("disconnected");
    expect(avatarState(true, "Request failed", "doing")).toBe("error");
    expect(avatarState(true, "", "planning")).toBe("planning");
    expect(avatarState(true, "", "doing")).toBe("doing");
    expect(avatarState(true, "", "checking")).toBe("checking");
    expect(avatarState(true, "", "acting")).toBe("acting");
    expect(avatarState(true, "", "unknown")).toBe("idle");
    expect(avatarState(true, "", "idle", true)).toBe("pending");
    expect(avatarStateLabel("pending")).toBe("Request pending");
    expect(avatarState(false, "", "idle", true)).toBe("disconnected");
    expect(avatarState(true, "Request uncertain", "idle", true)).toBe("error");
    expect(avatarStateLabel("checking")).toBe("Checking");
  });

  it("keeps optional account settings available to a household member", () => {
    const memberSections = SETTINGS_SECTIONS
      .filter(([id]) => canOpenSettingsSection(id, false))
      .map(([id]) => id);
    expect(memberSections).toEqual(expect.arrayContaining(["appearance", "general", "members", "member-preferences", "integrations", "notifications"]));
    expect(canOpenSettingsSection("household-profile", false)).toBe(false);
    expect(canOpenSettingsSection("household-profile", true)).toBe(true);
    expect(canOpenSettingsSection("household-profile", true, false)).toBe(false);
    expect(canOpenSettingsSection("members", true, false)).toBe(true);
    expect(canOpenSettingsSection("notifications", false)).toBe(true);
    expect(canOpenSettingsSection("members", false)).toBe(true);
    expect(canOpenSettingsSection("integrations", false)).toBe(true);
    expect(canOpenSettingsSection("skills", false)).toBe(false);
    expect(canOpenSettingsSection("skills", true)).toBe(true);
  });

  it("recognizes the configured desktop administrator independently of profile role", () => {
    expect(isCurrentDesktopAdmin({ onboarded: true, user: { is_active: true } })).toBe(true);
    expect(isCurrentDesktopAdmin({ onboarded: true, user: { is_active: false } })).toBe(false);
    expect(isCurrentDesktopAdmin({ onboarded: false, user: { is_active: true } })).toBe(false);
    expect(isCurrentDesktopAdmin({ onboarded: true, user: null })).toBe(false);
  });

  it("uses a stable home bucket for blank projects", () => {
    expect(projectKey("")).toBe("__home__");
    expect(projectKey("project-a")).toBe("project-a");
  });
});
