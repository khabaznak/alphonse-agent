import { expect, it, vi } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";
import { ConversationPartialReport } from "./ConversationPartialReport";
import { ConversationTimelineEntry } from "./ConversationTimelineEntry";
import { decodePartialReport, readConversationFailures, saveConversationFailures } from "./conversationFailures";
import { desktopHistoryMessages, mergeFreshConversationHistory } from "./conversationHistory";
import type { ChatMessage } from "./types";

it("restores a dismissed failure only beneath its original request after reloading history", () => {
  const storageValues = new Map<string, string>();
  const storage = { getItem: (key: string) => storageValues.get(key) ?? null, setItem: (key: string, value: string) => storageValues.set(key, value) } as unknown as Storage;
  const failedId = "a".repeat(32);
  const laterId = "b".repeat(32);
  saveConversationFailures(storage, "owner", [{ messageId: failedId, failureCode: "source_unavailable", dismissed: true }]);
  const reloaded: ChatMessage[] = mergeFreshConversationHistory([
    { id: laterId, role: "user", content: "Later request", created_at: "2026-11-25T10:01:00Z" },
    { id: failedId, role: "user", content: "Earlier request", created_at: "2026-11-25T10:00:00Z" },
  ], []);
  const render = (user: string) => renderToStaticMarkup(<>{reloaded.map((message) => <ConversationTimelineEntry key={message.id} message={message} questions={[]} user={user} timezone="UTC" onDone={async () => {}} projectName="" memoize={false} renderMarkdown={false} failures={readConversationFailures(storage, user)} onFailureDismissedChange={() => {}} />)}</>);
  const html = render("owner");
  expect(html.indexOf("Earlier request")).toBeLessThan(html.indexOf("Request failed · View details"));
  expect(html.indexOf("Request failed · View details")).toBeLessThan(html.indexOf("Later request"));
  expect(html.match(/Request failed · View details/g)).toHaveLength(1);
  expect(render("other")).not.toContain("Request failed · View details");
});

it("offers a recovery route only when one was supplied for this request", () => {
  const message: ChatMessage = { id: "a".repeat(32), role: "user", content: "Request" };
  const common = { message, questions: [], user: "owner", timezone: "UTC", onDone: async () => {},
    projectName: "", memoize: false, renderMarkdown: false,
    failures: [{ messageId: message.id, failureCode: "time_limit", dismissed: false }],
    onFailureDismissedChange: () => {} };
  expect(renderToStaticMarkup(<ConversationTimelineEntry {...common} />)).not.toContain("Review request status");
  expect(renderToStaticMarkup(<ConversationTimelineEntry {...common} onReviewRecovery={() => {}} />)).toContain("Review request status");
});

it("only offers Outlook settings from a live recovery result for its owner", () => {
  const message: ChatMessage = { id: "owner:hot", role: "assistant", content: "Refresh Microsoft access.",
    private_reply_owner: "owner", private_outlook_inbox: { status: "refresh_required" } };
  const common = { message, questions: [], user: "owner", timezone: "UTC", onDone: async () => {},
    projectName: "", memoize: false, renderMarkdown: false, failures: [], onFailureDismissedChange: () => {},
    onOpenOutlookSettings: () => {} };
  expect(renderToStaticMarkup(<ConversationTimelineEntry {...common} />)).toContain("Open Outlook / Hotmail settings");
  expect(renderToStaticMarkup(<ConversationTimelineEntry {...common} user="other" />)).not.toContain("Open Outlook / Hotmail settings");
  expect(renderToStaticMarkup(<ConversationTimelineEntry {...common} message={{ ...message, private_outlook_inbox: {
    status: "complete", result: { count: 0, observed_at: "2026-11-26T17:00:00Z", timezone: "UTC" },
  } }} />))
    .not.toContain("Open Outlook / Hotmail settings");
});

it("keeps contextual recovery owner-scoped, and drops unsupported actions in model prose", () => {
  const id = "c".repeat(32);
  const message: ChatMessage = {
    id, role: "user", source: "desktop", content: "Fixture request",
    failure_recovery: {
      reply: "**Je ne peux pas confirmer le résultat.** [Consultez le journal](https://example.com)",
      language: "fr-CA", activity: { label: "<b>Voir l’activité</b>", detail: "Vérification enregistrée." },
    },
  };
  const common = { message, questions: [], user: "owner", timezone: "UTC", onDone: async () => {},
    projectName: "", memoize: false, renderMarkdown: true,
    failures: [{ messageId: id, failureCode: "source_unavailable", dismissed: false }], onFailureDismissedChange: () => {} };
  const ownerHtml = renderToStaticMarkup(<ConversationTimelineEntry {...common} showFailureRecovery />);
  expect(ownerHtml).toContain('lang="fr-CA"');
  expect(ownerHtml).toContain("&lt;b&gt;Voir l’activité&lt;/b&gt;");
  expect(ownerHtml).toContain("Consultez le journal");
  expect(ownerHtml).not.toContain("href=");
  expect(renderToStaticMarkup(<ConversationTimelineEntry {...common} />)).not.toContain("Je ne peux pas");
  const malformed = { ...message, failure_recovery: { reply: "", language: "fr-CA" } };
  expect(renderToStaticMarkup(<ConversationTimelineEntry {...common} message={malformed} showFailureRecovery />)).toContain("Alphonse could not complete this request");
});

it("places the failure before its closed work log, with an honest unverified-answer message", () => {
  const message: ChatMessage = { id: "a".repeat(32), role: "user", content: "What should we do next?" };
  const html = renderToStaticMarkup(<ConversationTimelineEntry message={message} questions={[]} user="owner" timezone="UTC" onDone={async () => {}} projectName="" memoize={false} renderMarkdown={false} failures={[{messageId: message.id, failureCode: "answer_unverified", dismissed: false}]} onFailureDismissedChange={() => {}} workLogRequest={async () => ({}) as never} />);
  expect(html).toContain("The specific reason was not recorded.");
  expect(html).not.toContain("could not verify enough source information");
  expect(html.indexOf("Alphonse could not complete this request")).toBeLessThan(html.indexOf('class="conversation-work-log"'));
  expect(html).toMatch(/<details id="conversation-work-log-[^"]+" class="conversation-work-log">/);
});

it("keeps the work log available beside a report from the final reserved call", () => {
  const message: ChatMessage = {
    id: "d".repeat(32), role: "user", source: "desktop", content: "Fixture request",
    failure_code: "action_limit", failure_recovery: { reply: "I found the catalog entry.", language: "en" },
  };
  const html = renderToStaticMarkup(<ConversationTimelineEntry message={message} questions={[]} user="owner"
    timezone="UTC" onDone={async () => {}} projectName="" memoize={false} renderMarkdown
    failures={[]} onFailureDismissedChange={() => {}} showFailureRecovery
    workLogRequest={async () => { throw new Error("static render"); }} />);
  expect(html).toContain("I reached the tool call limit before finishing.");
  expect(html).toContain("I found the catalog entry.");
  expect(html).toContain("send a new request for just the remaining checks");
  expect(html).toContain("Work log");
});

it("keeps a partial report with its original request and uses fresh history for changed access", () => {
  const id = "c".repeat(32);
  const report = { kind: "partial", interruption: "model_unavailable",
    rows: [{ source: "gmail", status: "failed", reason: "renewal_required" },
      { source: "inventory", status: "configured", provider: "test-status", count: 1 }],
    open_checks: 3, open_criteria: [{ sources: ["gmail"] }, { hostname: "example.test", status: "unattempted" }],
    unresolved_action: false, next_action: "open_integrations" };
  const request: ChatMessage = { id, role: "user", source: "desktop", content: "Check my integrations" };
  const checked = { ...request, failure_recovery: report };
  const render = (message: ChatMessage, allowed = true) => renderToStaticMarkup(<ConversationTimelineEntry message={message}
    questions={[]} user="owner" timezone="UTC" onDone={async () => {}} projectName="" memoize={false} renderMarkdown={false}
    failures={[]} onFailureDismissedChange={() => {}} showPartialReport={allowed} onManageMcp={() => {}} />);

  const html = render(checked);
  expect(html.indexOf("Check my integrations")).toBeLessThan(html.indexOf("What I could verify"));
  expect(html).toContain("I couldn’t get a model response");
  expect(html).toContain("Access needed renewal");
  expect(html).toContain("1 enabled connection in settings");
  expect(html).toContain("Still to verify");
  expect(html).toContain("Gmail Inbox check");
  expect(html).toContain("Endpoint check for");
  expect(html).toContain("example.test");
  expect(html).toContain("I didn’t run this check.");
  expect(html).toContain("Other checks still open or unverified");
  expect(html).toContain("Settings → Integrations");
  expect(html).toContain("Open integration settings");
  expect(render(checked, false)).not.toContain("Access needed renewal");

  const [fresh] = mergeFreshConversationHistory([{ ...request, failure_recovery: { ...report,
    rows: [{ source: "evidence", status: "withheld" }], next_action: null } }], [checked]);
  const refreshed = render(fresh);
  expect(refreshed).toContain("Some earlier evidence is unavailable");
  expect(refreshed).not.toContain("Access needed renewal");
  expect(refreshed).not.toContain("Gmail Inbox check");
  expect(refreshed).not.toContain("Open integration settings");
});

it("localizes a pending report and removes actions without current evidence", () => {
  const report = decodePartialReport({ kind: "partial", interruption: "time_limit", rows: [
    { source: "calendar", status: "pending", details: "PRIVATE_DIAGNOSTIC" },
    { source: "inventory", status: "configured", provider: "google", count: 1 },
    { source: "inventory", status: "withheld" },
  ], open_checks: 2, open_criteria: [
    { sources: ["calendar"], description: "PRIVATE_DIAGNOSTIC" },
    { sources: ["calendar", "gmail"] },
    { sources: ["inventory"] },
    { hostname: "example.test", status: "unattempted" },
    { hostname: "example.test/private?secret", status: "unattempted" },
  ], unresolved_action: true, next_action: "open_gmail_settings" });
  expect(report).toBeDefined();
  const html = renderToStaticMarkup(<ConversationPartialReport report={report!} locale="es-MX" onOpenIntegrations={() => {}} />);
  expect(html).toContain('lang="es"');
  expect(html).toContain("Lo que pude verificar");
  expect(html).toContain("seguía pendiente");
  expect(html).toContain("sigue sin confirmarse");
  expect(html).toContain("1 conexión habilitada en Ajustes");
  expect(html).toContain("Falta verificar");
  expect(html).toContain("Eventos de Google Calendar para el período solicitado");
  expect(html).not.toContain("Cobertura de las integraciones habilitadas");
  expect(html).not.toContain("Comprobación de la bandeja de entrada de Gmail");
  expect(html).toContain("No hice esta comprobación.");
  expect(html).toContain("example.test");
  expect(html).not.toContain("/private?secret");
  expect(html).not.toContain("Abrir ajustes de Gmail");
  expect(html).not.toContain("PRIVATE_DIAGNOSTIC");
});

it("shows a checked unconfirmed action beneath its original request after reload", () => {
  const id = "e".repeat(32);
  const request: ChatMessage = { id, role: "user", source: "desktop", content: "Original request",
    created_at: "2026-12-06T16:00:00Z", failure_code: "action_unconfirmed" };
  const history = mergeFreshConversationHistory(desktopHistoryMessages({ private_cards_checked: true,
    messages: [request, { id: "f".repeat(32), role: "user", source: "desktop",
      content: "Unrelated request", created_at: "2026-12-06T16:01:00Z" }] }, "owner"), []);
  const common = { questions: [], user: "owner", timezone: "UTC", onDone: async () => {},
    projectName: "", memoize: false, renderMarkdown: false, failures: [], onFailureDismissedChange: () => {} };
  const html = renderToStaticMarkup(<>{history.map((message) => <ConversationTimelineEntry key={message.id}
    {...common} message={message} showFailureRecovery
    onReviewRecovery={message.id === id ? () => {} : undefined} />)}</>);
  expect(html.indexOf("Original request")).toBeLessThan(html.indexOf("Action outcome unconfirmed"));
  expect(html.indexOf("Action outcome unconfirmed")).toBeLessThan(html.indexOf("Unrelated request"));
  expect(html.match(/<strong>Action outcome unconfirmed<\/strong>/g)).toHaveLength(1);
  expect(html).toContain("Check the relevant device or service before trying again.");
  expect(html).toContain("Review request status");
  expect(html).not.toMatch(/>\s*(Stop|Retry|Abandon) request/);
  expect(renderToStaticMarkup(<ConversationTimelineEntry {...common} message={request} />))
    .not.toContain("Action outcome unconfirmed");
  expect(renderToStaticMarkup(<ConversationTimelineEntry {...common} message={request} showFailureRecovery active
    failures={[{ messageId: id, failureCode: "action_unconfirmed", dismissed: false }]} />))
    .not.toContain("An action may have happened");
  expect(renderToStaticMarkup(<ConversationTimelineEntry {...common} message={{ ...request, source: "telegram" }}
    showFailureRecovery />)).not.toContain("Action outcome unconfirmed");
  expect(renderToStaticMarkup(<ConversationTimelineEntry {...common} message={request} showFailureRecovery />))
    .not.toContain("Review request status");
  vi.stubGlobal("navigator", { language: "es-MX" });
  try {
    const spanish = renderToStaticMarkup(<ConversationTimelineEntry {...common} message={history[0]}
      showFailureRecovery onReviewRecovery={() => {}} />);
    expect(spanish).toContain('lang="es"');
    expect(spanish).toContain("Resultado de la acción sin confirmar");
    expect(spanish).toContain("Revisar el estado de la solicitud");
  } finally {
    vi.unstubAllGlobals();
  }
});

it("keeps a recorded provider quota distinct from a configured request budget", () => {
  const common = { kind: "partial", rows: [{ source: "inventory", status: "configured", provider: "google", count: 1 }],
    open_checks: 1, open_criteria: [], unresolved_action: false, next_action: null };
  const render = (interruption: string, locale: string) => renderToStaticMarkup(
    <ConversationPartialReport report={decodePartialReport({ ...common, interruption })!} locale={locale} />);
  const provider = render("model_provider_quota", "en");
  expect(provider).toContain("The model provider reported that its usage quota was reached.");
  expect(provider).toContain("enabled connection in settings");
  expect(provider).toContain("Checks still open or unverified");
  const request = render("input_budget_limit", "es");
  expect(request).toContain("presupuesto de entrada configurado para esta solicitud");
  expect(request).not.toContain("cuota de uso");
});

it.each([
  ["en-US", "Google Calendar", "A check was blocked before it ran.", "Still to verify"],
  ["es-MX", "Calendario de Google", "Una comprobación se bloqueó antes de ejecutarse.", "Falta verificar"],
])("names the verified source of a denial and the open check in %s", (locale, source, description, open) => {
  const report = decodePartialReport({ kind: "partial", interruption: "model_unavailable",
    rows: [{ source: "calendar", status: "denied" }], open_checks: 1,
    open_criteria: [{ sources: ["calendar"] }], unresolved_action: false, next_action: null });
  expect(report?.open_criteria).toEqual([{ sources: ["calendar"] }]);
  const html = renderToStaticMarkup(<ConversationPartialReport report={report!} locale={locale} onOpenIntegrations={() => {}} />);
  expect(html).toContain(`<strong>${source}</strong> · ${description}`);
  expect(html).toContain(open);
  expect(html).not.toContain("Checked Google Calendar");
  expect(html).not.toContain("<button");
});

it("shows the scope and consequence of incomplete Conversation coverage", () => {
  const report = decodePartialReport({ kind: "partial", interruption: "source_unavailable", rows: [
    { source: "conversation", status: "incomplete", scope: "search_matches", checked: 90, total: 91,
      source_id: "PRIVATE_SOURCE_ID" },
    { source: "conversation", status: "incomplete", scope: "message", checked: 4000, total: 8400 },
    { source: "conversation", status: "incomplete", scope: "search_matches", checked: 91, total: 90 },
  ], open_checks: 0, open_criteria: [], unresolved_action: false, next_action: null });
  expect(report?.rows).toHaveLength(2);
  const english = renderToStaticMarkup(<ConversationPartialReport report={report!} locale="en" />);
  expect(english).toContain("first 90 of 91 matches");
  expect(english).toContain("The remaining matches may contain relevant information.");
  expect(english).toContain("retrieved the first 4,000 of 8,400 characters of an earlier message");
  expect(english).not.toContain("PRIVATE_SOURCE_ID");
  const spanish = renderToStaticMarkup(<ConversationPartialReport report={report!} locale="es-MX" />);
  expect(spanish).toContain("primeras 90 de 91 coincidencias");
  expect(spanish).toContain("Las demás podrían contener información relevante.");
});


it("distinguishes raw message retrieval from exact model context omissions", () => {
  const report = decodePartialReport({ kind: "partial", interruption: "model_unavailable", rows: [
    { source: "conversation", status: "incomplete", scope: "message_context", checked: 21058, total: 26058,
      omitted_ranges: [[12000, 17000]] },
    { source: "conversation", status: "incomplete", scope: "message_context", checked: 21058, total: 26058,
      omitted_ranges: [[12000, 18000], [17000, 18100]] },
  ], open_checks: 0, open_criteria: [], unresolved_action: false, next_action: null });
  expect(report?.rows).toHaveLength(1);
  const html = renderToStaticMarkup(<ConversationPartialReport report={report!} locale="en" />);
  expect(html).toContain("retrieved a past message of 26,058 characters");
  expect(html).toContain("omitted characters 12,001–17,000");
  expect(html).toContain("Those passages could change the answer.");
});

it("explains an unreadable Conversation source and a safe way to verify the answer", () => {
  const report = decodePartialReport({
    kind: "partial", interruption: "source_changed",
    rows: [{ source: "conversation", status: "incomplete", scope: "message_context",
      checked: 11, total: 50, omitted_ranges: [[5, 44]], source_id: "PRIVATE_SOURCE" }],
    open_checks: 0, open_criteria: [], unresolved_action: false, next_action: null,
  })!;
  const english = renderToStaticMarkup(<ConversationPartialReport report={report} locale="en" />);
  expect(english).toContain("A Conversation source changed or became unavailable");
  expect(english).toContain("I can’t confirm the part of the answer that depends on the unchecked material.");
  expect(english).toContain("another source you can share");
  expect(english).not.toContain("PRIVATE_SOURCE");
  const spanish = renderToStaticMarkup(<ConversationPartialReport report={report} locale="es-MX" />);
  expect(spanish).toContain("cambió o dejó de estar disponible");
  expect(spanish).toContain("añade esa información a un mensaje nuevo");
});

it("restores the input-reservation report in the reply language under the original request", () => {
  vi.stubGlobal("navigator", { language: "en-US" });
  try {
    const failure_recovery = {
      kind: "partial", interruption: "input_reservation_limit", language: "es",
      rows: [
        { source: "conversation", status: "incomplete", scope: "search_matches", checked: 30, total: 50 },
        { source: "conversation", status: "incomplete", scope: "message_context",
          checked: 0, total: 548, omitted_ranges: [[0, 548]], source_id: "PRIVATE_SOURCE" },
      ],
      open_checks: 0, open_criteria: [], unresolved_action: false, next_action: null,
    };
    expect(decodePartialReport(failure_recovery)?.language).toBe("es");
    expect(decodePartialReport({ ...failure_recovery, language: "es-injected" })?.language).toBeUndefined();
    const message: ChatMessage = {
      id: "e".repeat(32), role: "user", source: "desktop", content: "¿Recuerdas la IP del boiler?",
      failure_code: "input_reservation_limit", failure_recovery,
    };
    const later: ChatMessage = { id: "f".repeat(32), role: "user", source: "desktop", content: "Otra pregunta" };
    const common = { questions: [], user: "owner", timezone: "UTC", onDone: async () => {},
      projectName: "", memoize: false, renderMarkdown: false, failures: [],
      onFailureDismissedChange: () => {}, showFailureRecovery: true, showPartialReport: true,
      workLogRequest: vi.fn() };
    const html = renderToStaticMarkup(<>{[message, later].map(item =>
      <ConversationTimelineEntry key={item.id} {...common} message={item} />)}</>);
    const heading = "No pude recuperar el dato que pediste";
    expect(html.indexOf(message.content)).toBeLessThan(html.indexOf(heading));
    expect(html.indexOf(heading)).toBeLessThan(html.indexOf(later.content));
    expect(html).toContain('lang="es"');
    expect(html).toContain("Alcancé el límite de contexto");
    expect(html).toContain("Encontré coincidencias en mensajes anteriores.");
    expect(html).toContain("Recuperé un mensaje anterior, pero su texto quedó fuera de la revisión.");
    const answer = html.slice(html.indexOf(heading), html.indexOf("</article>", html.indexOf(heading)));
    expect(answer).not.toMatch(/30 de 50|548 caracteres|Detalles de la búsqueda/);
    expect(html).toMatch(/<details[^>]*><summary>Work log<\/summary>.*Detalles de la búsqueda.*30 de 50.*548 caracteres.*<\/details>/);
    expect(html).not.toMatch(/<details[^>]* open|<button|PRIVATE_SOURCE|más reciente|mensaje nuevo/);
  } finally {
    vi.unstubAllGlobals();
  }
});

it.each([
  ["en-US", "supplied_time_unusable", "Task wasn’t scheduled", "Your request includes a date and time."],
  ["es-MX", "time_unresolved", "No se programó la tarea", "No pude confirmar una fecha y una hora válidas"],
] as const)("restores only the original verified scheduling refusal in %s", (locale, reason, title, outcome) => {
  vi.stubGlobal("navigator", { language: locale });
  try {
    const id = "e".repeat(32);
    const first: ChatMessage = { id, role: "user", source: "desktop", content: "Original schedule request",
      created_at: "2026-12-06T16:00:00Z", failure_code: "prerequisite_unavailable", schedule_failure: reason };
    const messages: ChatMessage[] = [
      first,
      { ...first, id: "f".repeat(32), content: "Later request", created_at: "2026-12-06T16:01:00Z",
        schedule_failure: { reason, private_note: "invalid upstream time bytes" } },
      { ...first, id: "a".repeat(32), content: "Request from another channel", source: "telegram" },
    ];
    const common = { questions: [], user: "owner", timezone: "UTC", onDone: async () => {},
      projectName: "", memoize: false, renderMarkdown: false, failures: [], onFailureDismissedChange: () => {},
      showFailureRecovery: true };
    const render = (checked: boolean, owner: string, entries = messages) => renderToStaticMarkup(<>
      {desktopHistoryMessages({ private_cards_checked: checked, messages: entries }, owner)
        .map((message) => <ConversationTimelineEntry key={message.id} {...common} message={message} />)}
    </>);
    const html = render(true, "owner");
    expect(html.indexOf("Original schedule request")).toBeLessThan(html.indexOf(title));
    expect(html.indexOf(title)).toBeLessThan(html.indexOf("Later request"));
    expect(html.match(new RegExp(`<strong>${title}</strong>`, "g"))).toHaveLength(1);
    expect(html).toContain(outcome);
    expect(html).toContain(`lang="${locale.split("-")[0]}"`);
    expect(html).not.toMatch(/invalid upstream time bytes|effects may be unconfirmed|Retry|Volver a intentar/);
    expect(render(false, "owner")).not.toContain(title);
    expect(render(true, "")).not.toContain(title);
  } finally {
    vi.unstubAllGlobals();
  }
});


it.each([
  ["en-US", "reply_question_consumed", "unsupported_operation", "This question already led to a schedule", "Review schedules"],
  ["es-MX", "reply_question_stale", "source_changed", "Ya no puedes responder a esta pregunta", "solicitud completa"],
] as const)("restores the verified %s linked scheduling outcome", (locale, reason, code, title, guidance) => {
  vi.stubGlobal("navigator", { language: locale });
  try {
    const id = "2".repeat(32);
    const targeted = { id, role: "user" as const, content: "Exact linked owner reply", source: "desktop",
      failure_code: code, schedule_failure: reason, schedule_reply_to: "3".repeat(32) };
    const [message] = desktopHistoryMessages({ private_cards_checked: true, messages: [targeted] }, "owner");
    expect(message.schedule_reply_to).toBeUndefined();
    const html = renderToStaticMarkup(<ConversationTimelineEntry message={message} questions={[]} user="owner" timezone="UTC"
      onDone={async () => {}} projectName="" memoize={false} renderMarkdown={false} failures={[]}
      onFailureDismissedChange={() => {}} onReviewSchedules={() => {}} showFailureRecovery />);
    expect(html).toContain(title);
    expect(html).toContain(guidance);
    expect(html).not.toMatch(/effects may be unconfirmed|Reintentar|Retry|Reply with a date and time/);
    expect(desktopHistoryMessages({ messages: [targeted] }, "owner")[0].schedule_failure).toBeUndefined();
    expect(desktopHistoryMessages({ private_cards_checked: true, messages: [{ ...targeted, failure_code: "cancel_requested" }] },
      "owner")[0].schedule_failure).toBeUndefined();
  } finally {
    vi.unstubAllGlobals();
  }
});

it.each([
  ["en", "Request stopped", "The model provider reported that its usage quota was reached.", "I don’t have any verified findings"],
  ["es", "Solicitud interrumpida", "El proveedor del modelo informó que se alcanzó su cuota de uso.", "No tengo ningún hallazgo verificado"],
])("shows an opening quota stop with no findings in %s", (locale, heading, cause, findings) => {
  const report = decodePartialReport({ kind: "partial", interruption: "model_provider_quota", rows: [],
    scope_unverified: true, open_checks: 0, open_criteria: [], unresolved_action: false, next_action: null });
  const html = renderToStaticMarkup(<ConversationPartialReport report={report!} locale={locale} />);
  expect(html).toContain(heading);
  expect(html).toContain(cause);
  expect(html).toContain(findings);
  expect(html).not.toContain("<button");
});

it.each([
  ["en", "input budget configured for this request", "any conclusions that depend on them are still unverified"],
  ["es", "presupuesto de entrada configurado para esta solicitud", "las conclusiones que dependen de ellas siguen sin verificarse"],
])("shows recorded Web excerpts and unresolved scope at the configured cap in %s", (locale, cause, remaining) => {
  const report = decodePartialReport({ kind: "partial", interruption: "input_budget_limit",
    rows: [
      { source: "web", status: "confirmed", hostname: "example.test", excerpt: "Official kit A=16 g." },
      { source: "web", status: "confirmed", hostname: "example.test", excerpt: "Official kit B=42 g." },
      { source: "web", status: "confirmed", hostname: "example.test", excerpt: "Official kit C=31 g." },
      { source: "web", status: "confirmed", hostname: "example.test/private", excerpt: "Private path." },
      { source: "web", status: "confirmed", hostname: "example.test", excerpt: "https://example.test/private" },
    ],
    scope_unverified: true, language: locale, open_checks: 1, open_criteria: [], unresolved_action: false,
    next_action: null });
  const html = renderToStaticMarkup(<ConversationPartialReport report={report!} />);
  expect(html).toContain(cause);
  expect(html).toContain(remaining);
  expect(html).toContain("<strong>example.test</strong>");
  expect(html).toContain("<q dir=\"auto\">Official kit A=16 g.</q>");
  expect(html).toContain("<q dir=\"auto\">Official kit B=42 g.</q>");
  expect(html).toContain("<q dir=\"auto\">Official kit C=31 g.</q>");
  expect(html).not.toContain("private");
  expect(html).not.toContain("<button");
});

it("shows only an independently checked Outlook count beside a withheld Gmail check", () => {
  const report = decodePartialReport({ kind: "partial", interruption: "source_changed",
    rows: [{ source: "gmail", status: "withheld" },
      { source: "outlook", status: "confirmed", count: 18, unit: "messages" },
      { source: "inventory", status: "configured", provider: "google", count: 1 }],
    open_checks: 1, open_criteria: [], unresolved_action: false, next_action: null });
  const html = renderToStaticMarkup(<ConversationPartialReport report={report!} locale="en" />);
  expect(html).toContain("Gmail");
  expect(html).toContain("The earlier result is unavailable.");
  expect(html).toContain("Outlook / Hotmail");
  expect(html).toContain("18 unread messages at the time of the check");
  expect(html).toContain("1 enabled connection in settings");
});

it("keeps the independently verified public excerpt visible when Gmail access changes in Spanish", () => {
  const rows = [
    { source: "gmail", status: "withheld" },
    { source: "web", status: "confirmed", hostname: "permits.example.test",
      excerpt: "The Cedar Permit Center is open on Saturday from 9 a.m. to 1 p.m." },
    { source: "web", status: "incomplete", hostname: "permits.example.test", excerpt: "Incomplete excerpt" },
    { source: "web", status: "confirmed", hostname: "permits.example.test/private", excerpt: "Invalid excerpt" },
  ];
  const payload = { kind: "partial", interruption: "source_changed", rows, language: "es",
    open_checks: 1, open_criteria: [], unresolved_action: false, next_action: null };
  const report = decodePartialReport(payload)!;
  const html = renderToStaticMarkup(<ConversationPartialReport report={report} />);
  expect(html).toContain("Gmail");
  expect(html).toContain("De una página web consultada");
  expect(html).toContain("<strong>permits.example.test</strong>");
  expect(html).toContain("<q dir=\"auto\">The Cedar Permit Center is open on Saturday from 9 a.m. to 1 p.m.</q>");
  expect(html).not.toContain("Incomplete excerpt");
  expect(html).not.toContain("Invalid excerpt");
  expect(decodePartialReport({ ...payload, rows: rows.slice(1) })?.rows).toEqual([]);
});

it.each([
  ["gmail_review_access_changed", "en", "Gmail access changed before I could finish the review.", "The remaining Gmail results are unverified."],
  ["gmail_review_stopped", "en", "I stopped the Gmail review as requested.", "The remaining Gmail results are unverified."],
  ["gmail_review_interrupted", "en", "The Gmail read was interrupted before I could verify its result.", "The remaining Gmail results are unverified."],
  ["gmail_review_access_changed", "es", "El acceso a Gmail cambió antes de que pudiera terminar la revisión.", "Los resultados restantes de Gmail siguen sin verificarse."],
  ["gmail_review_stopped", "es", "Detuve la revisión de Gmail como pediste.", "Los resultados restantes de Gmail siguen sin verificarse."],
  ["gmail_review_interrupted", "es", "La lectura de Gmail se interrumpió antes de que pudiera verificar el resultado.", "Los resultados restantes de Gmail siguen sin verificarse."],
])("shows the exact durable Gmail disposition %s in %s without earlier findings", (interruption, locale, reason, coverage) => {
  const report = decodePartialReport({ kind: "partial", interruption, scope_unverified: true,
    rows: [{ source: "web", status: "confirmed", hostname: "example.test", excerpt: "Old private preview" }],
    open_checks: 1, open_criteria: [{ hostname: "example.test", status: "unattempted" }],
    next_action: "open_gmail_settings", unresolved_action: true })!;
  expect(report.rows).toEqual([]);
  expect(report.open_criteria).toEqual([]);
  const html = renderToStaticMarkup(<ConversationPartialReport report={report} locale={locale}
    onOpenGmail={() => {}} onOpenIntegrations={() => {}} />);
  expect(html).toContain(reason);
  expect(html).toContain(coverage);
  expect(html).not.toContain("Old private preview");
  expect(html).not.toContain("example.test");
  expect(html.includes("<button")).toBe(interruption === "gmail_review_access_changed");
});

it("puts the live status immediately before the active request's work log", () => {
  const message: ChatMessage = { id: "a".repeat(32), role: "user", source: "desktop", content: "Fixture request" };
  const render = (active: boolean) => renderToStaticMarkup(<ConversationTimelineEntry message={message} questions={[]} user="owner"
    timezone="UTC" onDone={async () => {}} projectName="" memoize={false} renderMarkdown
    failures={[]} onFailureDismissedChange={() => {}} active={active}
    workLogRequest={async () => { throw new Error("static render"); }} />);
  expect(render(true)).toMatch(/class="conversation-request-work is-active"><div class="conversation-activity"[\s\S]*?<\/div><details id="conversation-work-log-[^"]+" class="conversation-work-log" open=""/);
  expect(render(false)).not.toContain('class="conversation-activity"');
});

it("renders one completed Work log after its owner reply using the request ID", () => {
  const request: ChatMessage = { id: "f".repeat(32), role: "user", content: "Check the connection" };
  const reply: ChatMessage = { id: `owner:${request.id}`, role: "assistant", content: "The MCP server responded" };
  const props = { questions: [], user: "owner", timezone: "UTC", onDone: async () => {},
    projectName: "", memoize: false, renderMarkdown: false, failures: [], onFailureDismissedChange: () => {},
    workLogRequest: async () => { throw new Error("static render"); } };
  const html = renderToStaticMarkup(<>
    <ConversationTimelineEntry {...props} message={request} workLogPlacement={{ kind: "after-reply" }} />
    <ConversationTimelineEntry {...props} message={reply} workLogPlacement={{ kind: "reply", request }} />
  </>);
  expect(html.match(/class="conversation-work-log"/g)).toHaveLength(1);
  expect(html.indexOf("The MCP server responded")).toBeLessThan(html.indexOf(`id="conversation-work-log-${request.id}"`));
  expect(html).not.toContain(`id="conversation-work-log-${reply.id}"`);
});

it.each([
  ["es", "No pude verificar mi respuesta", "Bloqueé la consulta a Home Assistant", "Ejecuté 5 comandos locales.",
    "1 indicó un posible error.", "Si el dispositivo aparece en Home Assistant"],
  ["en", "I held back my answer", "I blocked the Home Assistant lookup", "I ran 5 local commands.",
    "1 reported a possible error.", "If the device appears in Home Assistant"],
])("explains a blocked lookup and the independent local attempts in the recorded %s language",
(language, terminal, denied, local, nonzero, next) => {
  const report = decodePartialReport({ kind: "partial", interruption: "answer_unverified", language, rows: [
    { source: "mcp", status: "denied", reason: "effect_reconciliation_required", lookup: "home_assistant", query: "private-target" },
    { source: "local", status: "unconfirmed", count: 5, nonzero: 1, timed_out: 0, interrupted: 0, stderr: "private-output" },
  ], open_checks: 1, unresolved_action: false, next_action: "open_integrations" });
  expect(JSON.stringify(report)).not.toContain("private-");
  const html = renderToStaticMarkup(<ConversationPartialReport report={report!} onOpenIntegrations={() => {}} />);
  for (const text of [`lang="${language}"`, terminal, denied, local, nonzero, next]) expect(html).toContain(text);
  expect(html).not.toMatch(/<button|private-|effect_reconciliation_required|answer_unverified/);
});

it("ignores unsupported local counts and server labels while preserving uncertainty", () => {
  const report = decodePartialReport({ kind: "partial", interruption: "answer_unverified", language: "en", rows: [
    { source: "mcp", status: "denied", reason: "effect_reconciliation_required", lookup: "private-target" },
    { source: "local", status: "unconfirmed", count: 1, nonzero: 1, timed_out: 1, interrupted: 0 },
    { source: "local", status: "confirmed", count: 1, nonzero: 0, timed_out: 0, interrupted: 0 },
    { source: "local", status: "unconfirmed", count: 3, nonzero: 0, timed_out: 1, interrupted: 2 },
  ], open_checks: 1, unresolved_action: false, next_action: null });
  expect(report?.rows).toHaveLength(2);
  const html = renderToStaticMarkup(<ConversationPartialReport report={report!} />);
  expect(html).toContain("1 timed out. 2 were interrupted.");
  expect(html).toContain("I couldn’t confirm what the commands achieved.");
  expect(html).toContain("Check the earlier action in the connected app");
  expect(html).not.toMatch(/Home Assistant|private-target/);
});
