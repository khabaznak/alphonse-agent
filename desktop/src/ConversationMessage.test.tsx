import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { ConversationMessage } from "./ConversationMessage";
import type { ChatMessage } from "./types";

const render = (message: ChatMessage, renderMarkdown = true) => renderToStaticMarkup(<ConversationMessage message={message} timezone="America/Mexico_City" projectName="Trip" renderMarkdown={renderMarkdown} />);

describe("conversation content", () => {
  it("keeps exact clock notes available without repeating timestamps in the main answer", () => {
    const utc = "2026-12-17T03:38:30.116924+00:00";
    const first = utc + " (UTC; UTC " + utc + ")";
    const second = "2026-12-16T21:38:30.116924-06:00 (America/Mexico_City; UTC " + utc + ")";
    const note = "Host clock observed as of: " + first + "; " + second;
    const content = "Plan for January 2027.\n\n" + note;
    for (const markdown of [true, false]) {
      const html = render({ id: "a", role: "assistant", content }, markdown);
      expect(html).toContain("Plan for January 2027.");
      expect(html).toContain('<details class="message-clock"><summary>Clock details</summary>' + note + "</details>");
    }
    for (const label of ["Host clock observed as of", "Hora del sistema al consultar el reloj"]) {
      const localized = render({ id: "owner:a", role: "assistant", reply_language: "es-MX",
        content: "Revisa el horno a las 20:10.\n\n" + label + ": " + second });
      expect(localized).toContain("Detalles del reloj");
      expect(localized).toContain(second);
      expect(localized).not.toContain("Host clock");
      expect(localized).toContain("Revisa el horno a las 20:10.");
    }
    expect(render({ id: "u", role: "user", content })).not.toContain("<details");
    expect(render({ id: "a", role: "assistant", content: content + " Keep this visible." })).not.toContain("<details");
    expect(render({ id: "a", role: "assistant", content, private_reply_plain_text: true })).not.toContain("<details");
  });
  it("shows a verified cancellation and running-work uncertainty even if prose omits it", () => {
    const html = render({ id: "a", role: "assistant", content: "Listo.", committed_effect: {
      kind: "scheduled_task_cancelled", schedule_id: "fixture", name: "Pantry",
      execution_may_have_started: true,
    } });
    expect(html).toContain("Listo.");
    expect(html).toContain("Scheduled task cancelled: Pantry.");
    expect(html).toContain("The task may already have started.");
  });
  it("keeps user input literal while rendering assistant GFM and accessible media", () => {
    const content = "## Plan\n\n- [x] Booked\n\n| Item | Cost |\n| --- | --- |\n| Rail | 20 |\n\n![Receipt](/receipt.png)\n\n[Itinerary](https://example.com/trip.pdf)";
    const assistant = render({ id: "a", role: "assistant", content });
    expect(assistant).toContain('aria-label="Alphonse"');
    expect(assistant).toContain('<h2>Plan</h2>');
    expect(assistant).toContain('<table>');
    expect(assistant).toContain('alt="Receipt"');
    expect(assistant).toContain('href="https://example.com/trip.pdf"');
    expect(assistant).toContain('class="message-resource"');
    expect(assistant).toContain('type="checkbox"');
    const user = render({ id: "u", role: "user", content });
    expect(user).toContain('aria-label="You"');
    expect(user).toContain("## Plan");
    expect(user).not.toContain('<h2>');
    expect(user).not.toContain('<img');
  });
  it("preserves source, project and exact timestamp metadata without inventing content", () => {
    const html = render({ id: "a", role: "assistant", content: "Could not save the file.", source: "telegram", project_id: "trip", created_at: "2026-10-29T18:30:00Z" });
    expect(html).toContain("Telegram");
    expect(html).toContain("Project · Trip");
    expect(html).toContain('dateTime="2026-10-29T18:30:00Z"');
    expect(html).toContain("Could not save the file.");
    expect(html).not.toContain("Booked");
  });
  it("retains plain-text diagnostics and does not execute embedded HTML or unsafe links", () => {
    expect(render({ id: "a", role: "assistant", content: "**plain**" }, false)).not.toContain('<strong>');
    const html = render({ id: "a", role: "assistant", content: '<script>alert(1)</script>\n\n[bad](javascript:alert)' });
    expect(html).not.toContain('<script>');
    expect(html).not.toContain('href="javascript:');
    expect(render({ id: "s", role: "system", content: "Connection lost" })).toContain('aria-label="System notice"');
  });
  it("renders private mail summaries without creating links or remote image requests", () => {
    const content = "![probe](https://example.invalid/image.png)\nhttps://example.invalid/link";
    const html = render({ id: "mail", role: "assistant", content, private_reply_plain_text: true });
    expect(html).toContain(content);
    expect(html).not.toContain("href=");
    expect(html).not.toContain("<img");
  });
  it("shows a verified zero from Outlook Inbox with its observation time and locale", () => {
    const html = render({ id: "outlook", role: "assistant", content: "Fallback copy", private_reply_owner: "owner",
      private_outlook_inbox: { status: "complete", result: {
        count: 0, observed_at: "2026-11-26T17:00:00Z", timezone: "America/Mexico_City", locale: "fr-FR",
      } } });
    expect(html).toContain('aria-label="Outlook / Hotmail Inbox result"');
    expect(html).toContain("<dt>Unread messages</dt><dd><bdi lang=\"fr-FR\">0</bdi></dd>");
    expect(html).toContain('dateTime="2026-11-26T17:00:00Z" lang="fr-FR"');
    expect(html).toContain("26 nov. 2026");
    expect(html).not.toContain("Fallback copy");
  });
  it("keeps the Spanish status report visible alongside a verified Outlook result", () => {
    const html = render({ id: "outlook-mixed", role: "assistant", content: "Private fallback", private_reply_owner: "owner",
      private_card_companion: "Sin verificar: MCP y Telegram.",
      private_outlook_inbox: { status: "complete", result: {
        count: 2, observed_at: "2026-11-26T17:00:00Z", timezone: "America/Mexico_City",
      } } });
    expect(html).toContain('<dd><bdi>2</bdi></dd>');
    expect(html).toContain("Sin verificar: MCP y Telegram.");
    expect(html).not.toContain("Private fallback");
  });

  it("shows the independently verified Gmail and Settings findings below the Outlook result", () => {
    const html = render({ id: "mixed-inbox", role: "assistant", content: "Untrusted fallback", private_reply_owner: "owner",
      private_outlook_inbox: { status: "complete", result: {
        count: 9, observed_at: "2026-11-26T17:00:00Z", timezone: "America/Mexico_City",
        question: "Which dates should I check in Google Calendar?",
        independent_findings: {
          gmail: { status: "complete", count: 4, unit: "messages", observed_at: "2026-11-26T17:00:00Z" },
          settings: { status: "complete", integrations: [{ provider: "google", count: 1 }] },
        },
      } } });
    expect(html).toContain('<dd><bdi>9</bdi></dd>');
    expect(html).toContain("Gmail Inbox has 4 unread messages.");
    expect(html).toContain("Enabled integrations in Settings: google (1).");
    expect(html).toContain("Which dates should I check in Google Calendar?");
    expect(html).not.toContain("Untrusted fallback");
  });

  it("renders the private result and visible literal sources only for the owning reply", () => {
    const message: ChatMessage = { id: "mail", role: "assistant", content: "fallback", private_reply_owner: "owner",
      private_reply_surface: { surfaceId: "private-gmail:mail", catalogId: "alphonse.desktop.catalog.v2", dataModel: {}, components: {
        root: { id: "root", component: "Card", children: ["sources"] },
        sources: { id: "sources", component: "Disclosure", label: "Reviewed sources", children: ["subject"] },
        subject: { id: "subject", component: "Text", text: "Packing [updated] <latest>" },
      } } };
    const html = render(message);
    expect(html).toContain("provider-evidence-pane");
    expect(html).toContain(">Reviewed sources</h4>");
    expect(html).not.toContain("<details");
    expect(html).toContain("Packing [updated] &lt;latest&gt;");
    expect(html).not.toContain("fallback");
    expect(render({ ...message, private_reply_owner: undefined })).not.toContain("Packing");
  });
});
