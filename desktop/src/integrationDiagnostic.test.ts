import { describe, expect, it } from "vitest";
import { desktopHistoryMessages } from "./conversationHistory";
import { decodeIntegrationDiagnostic } from "./integrationDiagnostic";

const fixture = {
  version: 1, receipt_id: "a".repeat(32), provider: "gmail", capability: "inbox_unread", unit: "messages",
  configured: "yes", contact: "no", attempted_at: "2026-12-08T18:00:00Z", expires_at: "2026-12-08T18:05:00Z",
  phase: "preflight", disposition: "missing_grant", authorization: "missing", credential: "current",
};

describe("integration diagnostic projections", () => {
  it("copies only supported facts from checked owner history", () => {
    const integration_diagnostic = {
      ...fixture, authority: { connection_id: "private-account" },
      action: { kind: "grant_access", id: fixture.receipt_id, connection_id: "private-account" },
    };
    const reply = { id: "owner:" + "b".repeat(32), role: "assistant" as const, source: "desktop",
      content: "The author’s answer", integration_diagnostic };
    expect(desktopHistoryMessages({ messages: [reply] }, "owner")[0].integration_diagnostic).toBeUndefined();
    expect(desktopHistoryMessages({ private_cards_checked: true, messages: [reply] }, "")[0].integration_diagnostic).toBeUndefined();
    const [checked] = desktopHistoryMessages({ private_cards_checked: true, messages: [reply] }, "owner");
    expect(checked.content).toBe(reply.content);
    expect(checked.private_reply_owner).toBe("owner");
    expect(checked.integration_diagnostic).toEqual({ ...fixture, action: { kind: "grant_access", id: fixture.receipt_id } });
  });

  it("drops actions for an incomplete provider response and rejects a forged count", () => {
    const incomplete = { ...fixture, phase: "verification", disposition: "incomplete", contact: "yes", authorization: "granted" };
    expect(decodeIntegrationDiagnostic({ ...incomplete, action: { kind: "grant_access", id: fixture.receipt_id }, count: 9 }))
      .toEqual(incomplete);
    expect(decodeIntegrationDiagnostic({ ...fixture, disposition: "verified", count: 0 })).toBeUndefined();
  });

  it("retains distinct maintenance and post-maintenance zero receipts", () => {
    const maintenance = { ...fixture, phase: "settings", disposition: "maintenance_confirmed", authorization: "granted",
      kind: "grant_access", completed_at: fixture.attempted_at };
    const recheck = { ...fixture, receipt_id: "c".repeat(32), phase: "verification", disposition: "verified",
      authorization: "granted", contact: "yes", count: 0 };
    const result = decodeIntegrationDiagnostic({ ...maintenance, maintenance, recheck_status: "complete", recheck });
    expect(result?.maintenance).toEqual(maintenance);
    expect(result?.recheck).toEqual(recheck);
  });
});
