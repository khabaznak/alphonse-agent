import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { AccountServiceCards } from "./OptionalIntegrations";
import type { Catalog } from "./integrationManagement";

const catalog: Catalog = { actor_user_id: "owner", connections: [{ connection_id: "mail", provider: "google", display_name: "Home", revision: 1, status: "connected", health_code: "ok", capabilities: ["mail_read"] }], grants: [], members: [], providers: [{ provider: "google", capabilities: ["mail_read", "calendar_read"] }], sources: [], skills: [], bindings: [], projects: [] };

describe("email and calendar integrations", () => {
  it("shows Google and Microsoft services with their actual availability", () => {
    const html = renderToStaticMarkup(<AccountServiceCards catalog={catalog} onChoose={() => {}} />);
    expect(html).toContain("Gmail");
    expect(html).toContain("Google Calendar");
    expect(html).toContain("Outlook / Hotmail");
    expect(html).toContain("Outlook Calendar");
    expect(html).toContain("Not yet available");
    expect(html).toContain("1 account connected");
    expect(html).toContain("Available to connect");
    expect(html).toContain("Provider setup required");
  });
  it("does not claim accounts are available when management fails", () => {
    const html = renderToStaticMarkup(<AccountServiceCards catalog={null} unavailable onChoose={() => {}} />);
    expect(html).toContain("Account management unavailable");
    expect(html).not.toContain("Available to connect");
  });
  it("keeps a renewable Gmail account connected while flagging revoked sessions", () => {
    const stale = { ...catalog, owner_gmail_setup_only: true, connections: [{ ...catalog.connections[0], access_token_status: "refresh_required" }] };
    const html = renderToStaticMarkup(<AccountServiceCards catalog={stale} onChoose={() => {}} />);
    expect(html).toContain("1 account connected");
    const lost = { ...stale, connections: [{ ...stale.connections[0], status: "reauth_required" }] };
    expect(renderToStaticMarkup(<AccountServiceCards catalog={lost} onChoose={() => {}} />)).toContain("Account needs attention");
  });
  it("shows Calendar reads and edits as connected when tokens can be renewed", () => {
    const stale = { ...catalog.connections[0], access_token_status: "refresh_required" };
    const calendarCatalog = { ...catalog, owner_google_setup_only: true, connections: [
      { ...stale, connection_id: "read", capabilities: ["calendar_read"] },
      { ...stale, connection_id: "edit", capabilities: ["calendar_write"] },
    ], providers: [{ provider: "google", capabilities: ["calendar_read", "calendar_write"] }] };
    const html = renderToStaticMarkup(<AccountServiceCards catalog={calendarCatalog} onChoose={() => {}} />);
    const cards = html.match(/<article\b.*?<\/article>/g) ?? [];
    expect(cards.find(card => card.includes(">Google Calendar editing</h3>"))).toContain("1 account connected");
    expect(cards.find(card => card.includes(">Google Calendar</h3>"))).toContain("1 account connected");
  });
  it("does not mark an account connected when its credentials are unavailable", () => {
    const unavailable = { ...catalog, connections: [{ ...catalog.connections[0], credential_health: "credential_backend_unavailable", access_token_status: "unavailable" }] };
    const html = renderToStaticMarkup(<AccountServiceCards catalog={unavailable} onChoose={() => {}} />);
    expect(html).toContain("Account needs attention");
    expect(html).not.toContain("1 account connected");
  });
  it("shows Outlook and calendar as unavailable in the owner runtime", () => {
    const html = renderToStaticMarkup(<AccountServiceCards catalog={{ ...catalog, owner_gmail_setup_only: true }} onChoose={() => {}} />);
    expect(html).toContain("Gmail");
    expect(html).toContain("Google Calendar");
    expect(html).toContain("Outlook / Hotmail");
    expect(html).toContain("Not yet available in this version");
    expect(html).toMatch(/disabled="" aria-label="Unavailable Outlook \/ Hotmail"/);
  });
  it("offers the narrow Outlook Inbox service while leaving Outlook Calendar unavailable", () => {
    const outlookCatalog = { ...catalog, owner_gmail_setup_only: true, owner_outlook_inbox_setup: true,
      providers: [...catalog.providers, { provider: "microsoft", capabilities: ["outlook_inbox_unread"] }] };
    const html = renderToStaticMarkup(<AccountServiceCards catalog={outlookCatalog} onChoose={() => {}} />);
    expect(html).toContain("Check the unread count in your Outlook or Hotmail Inbox.");
    expect(html).toMatch(/data-outlook-inbox-card="true" aria-label="Connect Outlook \/ Hotmail"/);
    expect(html).toContain("Outlook Calendar");
    expect(html).toContain("Not yet available");
  });
});
