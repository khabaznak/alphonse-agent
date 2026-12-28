import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { AccountServiceDetail, type AccountServiceDetailProps } from "./AccountServiceDetail";
import type { Catalog, Connection } from "./integrationManagement";

const account = (overrides: Partial<Connection> = {}): Connection => ({
  connection_id: "one", provider: "google", display_name: "Gmail", revision: 1,
  status: "connected", health_code: "ok", capabilities: ["mail_read"], ...overrides,
});
const catalog: Catalog = { actor_user_id: "owner", owner_gmail_setup_only: true,
  providers: [{ provider: "google", capabilities: ["mail_read"] }], connections: [],
  grants: [], members: [], sources: [], skills: [], bindings: [], projects: [] };
const props = (value: Partial<AccountServiceDetailProps> = {}): AccountServiceDetailProps => ({
  catalog, provider: "google", capability: "mail_read", busy: false,
  onRefresh: vi.fn(), onConnect: vi.fn(), onReconnect: vi.fn(), onGrant: vi.fn(),
  onPause: vi.fn(), onDisconnect: vi.fn(), onRetryDeletion: vi.fn(), ...value,
});

describe("account service detail", () => {
  it("keeps same-named records separate and labels their distinct states", () => {
    const value = { ...catalog, connections: [account({ access_token_status: "refresh_required" }),
      account({ connection_id: "two", status: "reauth_required", capabilities: [] })] };
    const html = renderToStaticMarkup(<AccountServiceDetail {...props({ catalog: value })} />);
    expect(html).toContain("Gmail · account 1");
    expect(html).toContain("Gmail · account 2");
    expect(html).toContain("renew access automatically on the next Gmail search");
    expect(html).toContain("Finish connecting");
    expect(html).not.toContain("Capabilities for next consent");
    expect(html).toContain("<details class=\"integration-connect-form\"><summary>Add another account</summary>");
  });
  it("disables reconnect for an owner account with additional service permissions", () => {
    const value = { ...catalog, connections: [account({ status: "reauth_required", capabilities: ["mail_read", "calendar_read"] })] };
    const html = renderToStaticMarkup(<AccountServiceDetail {...props({ catalog: value })} />);
    expect(html).toContain("preserve its existing permissions");
    expect(html).toMatch(/<button type="button" disabled="">Reconnect/);
  });
  it("asks for Google sign-in only when Calendar cannot renew access", () => {
    const render = (status: string) => renderToStaticMarkup(<AccountServiceDetail {...props({
      capability: "calendar_read",
      catalog: { ...catalog, owner_google_setup_only: true,
        providers: [{ provider: "google", capabilities: ["calendar_read"] }],
        connections: [account({ capabilities: ["calendar_read"], status, access_token_status: "refresh_required" })] },
    })} />);
    const renewable = render("connected");
    expect(renewable).toContain("renew access automatically on the next calendar check");
    expect(renewable).not.toContain("Reconnect required");
    const revoked = render("reauth_required");
    expect(revoked).toContain("Sign in again with Google");
    expect(revoked).not.toContain("automatically");
  });
  it("uses Outlook-specific wording and reports missing provider configuration", () => {
    const html = renderToStaticMarkup(<AccountServiceDetail {...props({ provider: "microsoft" })} />);
    expect(html).toContain("Outlook / Hotmail");
    expect(html).toContain("Provider setup is required");
    expect(html).toContain("Continue to Microsoft");
    expect(html).not.toContain("Continue to Google");
  });
  it("explains when a connected Gmail account still needs an INBOX grant", () => {
    const html = renderToStaticMarkup(<AccountServiceDetail {...props({ catalog: { ...catalog, connections: [account()] } })} />);
    expect(html).toContain("Grant INBOX access before asking for the unread count");
    expect(html).toContain("Manage access");
  });
  it("offers credential refresh after an expired Gmail connection has Inbox access", () => {
    const connected = account({ access_token_status: "refresh_required" });
    const grant = { grant_id: "grant", connection_id: "one", grantor_user_id: "owner", beneficiary_user_id: "owner",
      project_id: null, operations: ["mail_read"], resources: ["INBOX"], recipient_user_ids: ["owner"],
      expires_at: new Date(Date.now() + 60_000).toISOString(), revision: 1, revoked_at: "" };
    const value = props({ onRefreshAccess: vi.fn(), catalog: { ...catalog, connections: [connected] } });
    const before = renderToStaticMarkup(<AccountServiceDetail {...value} />);
    expect(before).toContain("Connected");
    expect(before).toContain("Manage access");
    expect(before).not.toContain('>Refresh access<');
    const after = renderToStaticMarkup(<AccountServiceDetail {...value} catalog={{ ...value.catalog, grants: [grant] }} />);
    expect(after).toContain('>Refresh access<');
  });
  it("offers separate content access and refreshes with a content-only grant", () => {
    const connected = account({ access_token_status: "refresh_required" });
    const grant = { grant_id: "content", connection_id: "one", grantor_user_id: "owner", beneficiary_user_id: "owner",
      project_id: null, operations: ["mail_content_read"], resources: ["INBOX"], recipient_user_ids: ["owner"],
      expires_at: new Date(Date.now() + 60_000).toISOString(), revision: 1, revoked_at: "" };
    const value = props({ onRefreshAccess: vi.fn(), onGrantContent: vi.fn(),
      catalog: { ...catalog, owner_gmail_content_setup: true, connections: [connected] } });
    const before = renderToStaticMarkup(<AccountServiceDetail {...value} />);
    expect(before).toContain('Grant Inbox content access');
    expect(before).not.toContain('>Refresh access<');
    const after = renderToStaticMarkup(<AccountServiceDetail {...value} catalog={{ ...value.catalog, grants: [grant] }} />);
    expect(after).toContain('Manage Inbox content access');
    expect(after).toContain('>Refresh access<');
    expect(after).not.toContain('Grant INBOX access before asking for the unread count');
  });
  it("does not label unavailable credentials or another service as connected", () => {
    const accounts = [account({ credential_health: 'credential_backend_unavailable', access_token_status: 'unavailable' }), account({ connection_id: 'two', capabilities: ['calendar_read'] })];
    const html = renderToStaticMarkup(<AccountServiceDetail {...props({ catalog: { ...catalog, connections: accounts } })} />);
    expect(html).toContain('Credentials unavailable');
    expect(html).toContain('Service not enabled');
    expect(html).not.toContain('Manage access');
  });
  it("does not claim a generic Outlook token needs reconnect merely because refresh is required", () => {
    const microsoft = account({ provider: 'microsoft', access_token_status: 'refresh_required' });
    const html = renderToStaticMarkup(<AccountServiceDetail {...props({ provider: 'microsoft', catalog: { ...catalog, owner_gmail_setup_only: false, connections: [microsoft] } })} />);
    expect(html).toContain('Connected');
    expect(html).not.toContain('Reconnect required');
  });
  it("offers visible removal and retains disconnected records for cleanup", () => {
    const accounts = [account({ status: 'reauth_required', capabilities: [] }), account({ connection_id: 'two', status: 'disconnected', credential_deletion_pending: true })];
    const html = renderToStaticMarkup(<AccountServiceDetail {...props({ catalog: { ...catalog, connections: accounts } })} />);
    expect(html).toContain('Remove account…');
    expect(html).toContain('Removed accounts (1) · cleanup needs attention');
    expect(html).toContain('Retry credential deletion');
  });
});
