// @vitest-environment jsdom
import { act } from "react";
import { createRoot } from "react-dom/client";
import { expect, it, vi } from "vitest";
import { ConversationWorkLog } from "./ConversationWorkLog";
import { ConversationFailure } from "./ConversationFailure";
import type { OwnerRequest } from "./ownerConversation";

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

it("summarizes recorded observations while preserving grouped technical details and uncertainty", async () => {
  const container = document.createElement("div"); document.body.appendChild(container);
  const root = createRoot(container);
  const request = vi.fn(async () => ({ status: "running", failure_code: null, notice: "May be incomplete.",
    activity: { recorded_action_count: 3, unconfirmed_effect_count: 2, pending_tool: true, latest: { tool_kind: "web_search", outcome: "no_results", effects: "not_reported" } },
    events: [{ label: "Local command", outcome: "Command returned exit code 1; effects are unconfirmed" },
      { label: "Local command", outcome: "Command returned exit code 1; effects are unconfirmed" },
      { label: "Searched the web", outcome: "No results returned" }] })) as unknown as OwnerRequest;
  await act(async () => { root.render(<ConversationWorkLog request={request} messageId={"a".repeat(32)} active />); });
  expect(container.textContent).toContain("3 tool observations recorded.");
  expect(container.textContent).toContain("A tool request was recorded; whether it ran is unconfirmed.");
  expect(container.textContent).toContain("Web search: no results were returned.");
  expect(container.textContent).toContain("The log cannot confirm the effects of some recorded actions.");
  expect(container.textContent).toContain("Command returned exit code 1; effects are unconfirmed (2 times)");
  const technical = container.querySelector<HTMLDetailsElement>(".conversation-work-log-details")!;
  expect(technical.open).toBe(false);
  expect(technical.textContent).toContain("Searched the web · No results returned");
  expect(request).toHaveBeenCalledWith("experimental_owner_work_log", { message_id: "a".repeat(32) });
  await act(async () => { root.unmount(); }); container.remove();
});

it("supports older work logs without inventing effects or pending work", async () => {
  const container = document.createElement("div"); const root = createRoot(container);
  const request = vi.fn(async () => ({ status: "completed", failure_code: null, notice: "May be incomplete.", events: [] })) as unknown as OwnerRequest;
  await act(async () => { root.render(<ConversationWorkLog request={request} messageId={"a".repeat(32)} active />); });
  expect(container.textContent).toContain("No tool observations were recorded for this request.");
  expect(container.textContent).not.toContain("whether it ran");
  expect(container.textContent).not.toContain("Effects of local commands");
  await act(async () => { root.unmount(); });
});

it.each([
  ["en-US", "No tool observations recorded yet.", "No tool observations were recorded for this request."],
  ["es-MX", "Aún no se han registrado observaciones de herramientas.", "No se registraron observaciones de herramientas para esta solicitud."],
])("distinguishes a running empty Work log from a finished one in %s", async (locale, running, settled) => {
  const container = document.createElement("div");
  const root = createRoot(container);
  const language = vi.spyOn(navigator, "language", "get").mockReturnValue(locale);
  let status = "running";
  const request = vi.fn(async () => ({ status, failure_code: null, notice: "May be incomplete.", events: [],
    activity: { recorded_action_count: 0, unconfirmed_effect_count: 0, pending_tool: false, latest: null } })) as unknown as OwnerRequest;
  const render = (historyRevision: number) => root.render(<ConversationWorkLog request={request} messageId={"a".repeat(32)} historyRevision={historyRevision} active />);
  try {
    await act(async () => render(0));
    expect(container.textContent).toContain(running);
    status = "completed";
    await act(async () => render(1));
    expect(container.textContent).toContain(settled);
    expect(container.textContent).not.toContain(running);
  } finally {
    await act(async () => root.unmount());
    language.mockRestore();
  }
});

it.each([
  ["en-US", "mcp_connection", "recorded", "The MCP server responded and returned its tool list."],
  ["en-US", "mcp_connection", "source_failed", "The MCP connection check could not be completed."],
  ["en-US", "mcp_connection", "not_dispatched", "The MCP connection check did not run."],
  ["es-MX", "mcp_connection", "recorded", "El servidor MCP respondió y devolvió su lista de herramientas."],
  ["es-MX", "mcp_connection", "source_failed", "No se pudo comprobar la conexión MCP."],
  ["es-MX", "mcp_connection", "not_dispatched", "La comprobación de la conexión MCP no se ejecutó."],
  ["en-US", "mcp_connection", "source_withheld", "The MCP connection result is no longer available."],
  ["es-MX", "mcp_connection", "source_withheld", "El resultado de la comprobación de la conexión MCP ya no está disponible."],
  ["en-US", "mcp_tool", "not_dispatched", "The MCP tool did not run."],
  ["es-MX", "mcp_tool", "not_dispatched", "La herramienta MCP no se ejecutó."],
])("reports MCP activity in %s for %s with outcome %s", async (locale, toolKind, outcome, expected) => {
  const container = document.createElement("div");
  const root = createRoot(container);
  const language = vi.spyOn(navigator, "language", "get").mockReturnValue(locale);
  const request = vi.fn(async () => ({ status: "completed", failure_code: null, notice: "May be incomplete.", events: [],
    activity: { recorded_action_count: 1, unconfirmed_effect_count: 0, pending_tool: false,
      latest: { tool_kind: toolKind, outcome, effects: "not_reported" } } })) as unknown as OwnerRequest;
  try {
    await act(async () => root.render(<ConversationWorkLog request={request} messageId={"c".repeat(32)} active={false} revealFailure />));
    const summary = [...container.querySelectorAll("p")].find((paragraph) => paragraph.textContent === expected);
    expect(summary?.lang).toBe(locale.split("-")[0]);
    expect(container.querySelector('[role="note"]')).toBeNull();
  } finally {
    await act(async () => root.unmount());
    language.mockRestore();
  }
});

it("shows the selected Gmail date range and live counts outside a closed work log", async () => {
  vi.useFakeTimers();
  const container = document.body.appendChild(document.createElement("div"));
  const root = createRoot(container);
  const timezone = "America/Mexico_City";
  const start = "2026-11-19T04:00:00.000Z";
  const end = "2026-11-29T04:00:00.000Z";
  const formatter = new Intl.DateTimeFormat(undefined, { timeZone: timezone, month: "short", day: "numeric", year: "numeric" });
  const windowLabel = formatter.formatRange(new Date(start), new Date(end));
  let pages = 0;
  let messages = 0;
  let observations = 0;
  const request = vi.fn(async () => ({ status: "running", failure_code: null, notice: "May be incomplete.", events: [],
    activity: { recorded_action_count: observations, unconfirmed_effect_count: 0, pending_tool: true },
    gmail_review: { lookback_days: 10, start_at: start, end_at: end, pages_checked: pages, messages_reviewed: messages },
  })) as unknown as OwnerRequest;
  const render = (active: boolean) => root.render(<ConversationWorkLog request={request} messageId={"a".repeat(32)} timezone={timezone} active={active} />);
  try {
    await act(async () => render(true));
    const status = container.querySelector<HTMLElement>(".conversation-gmail-progress")!;
    const workLog = container.querySelector<HTMLDetailsElement>(".conversation-work-log")!;
    expect(status.closest("details")).toBeNull();
    expect(status.getAttribute("role")).toBe("status");
    expect(status.textContent).toContain("Gmail review · Past 10 days");
    expect(status.textContent).toContain(windowLabel);
    expect(status.textContent).toContain("0 pages checked · 0 messages checked so far");
    expect(container.textContent).not.toContain("whether it ran is unconfirmed");
    expect(workLog.textContent).not.toContain("No tool observations recorded yet.");
    await act(async () => { workLog.open = false; workLog.dispatchEvent(new Event("toggle")); });
    expect(workLog.open).toBe(false);
    pages = 6;
    messages = 117;
    await act(async () => vi.advanceTimersByTimeAsync(2000));
    expect(status.textContent).toContain("6 pages checked · 117 messages checked so far");
    expect(workLog.open).toBe(false);
    expect(workLog.textContent).not.toContain("No tool observations recorded yet.");
    pages = 31;
    messages = 317;
    await act(async () => vi.advanceTimersByTimeAsync(2000));
    expect(status.textContent).toContain("31 pages checked · 317 messages checked so far");
    expect(status.textContent).toContain(windowLabel);
    expect(workLog.open).toBe(false);
    observations = 1;
    await act(async () => vi.advanceTimersByTimeAsync(2000));
    expect(workLog.textContent).toContain("1 tool observation recorded.");
    await act(async () => render(false));
    expect(container.querySelector(".conversation-gmail-progress")).toBeNull();
  } finally {
    await act(async () => root.unmount());
    container.remove();
    vi.useRealTimers();
  }
});

it.each([
  { start_at: "private field" },
  { pages_checked: -1 },
  { messages_reviewed: 317.5 },
  { messages_reviewed: Number.MAX_SAFE_INTEGER + 1 },
])("omits malformed live Gmail progress %j without hiding otherwise valid recorded work", async (invalid) => {
  const container = document.createElement("div");
  const root = createRoot(container);
  const request = vi.fn(async () => ({ status: "running", failure_code: null, notice: "May be incomplete.", events: [],
    gmail_review: { lookback_days: 10, start_at: "2026-11-19T04:00:00.000Z", end_at: "2026-11-29T04:00:00.000Z",
      pages_checked: 31, messages_reviewed: 317, ...invalid },
  })) as unknown as OwnerRequest;
  await act(async () => root.render(<ConversationWorkLog request={request} messageId={"a".repeat(32)} active />));
  expect(container.querySelector(".conversation-gmail-progress")).toBeNull();
  expect(container.textContent).toContain("No tool observations recorded yet.");
  expect(container.textContent).not.toContain("private field");
  await act(async () => root.unmount());
});

it("shows each Gmail label in search order while technical details are closed", async () => {
  const container = document.createElement("div"); const root = createRoot(container);
  const request = vi.fn(async () => ({ status: "completed", failure_code: null, notice: "May be incomplete.",
    activity: { recorded_action_count: 3, unconfirmed_effect_count: 0, pending_tool: false,
      latest: { tool_kind: "mail_search", outcome: "recorded", effects: "not_reported", gmail_label: "Family/School" } },
    events: ["Inbox", "Family/School", "Family/School"].map((gmail_label) => ({
      label: "Searched Gmail", outcome: "Observation recorded", gmail_label,
    })),
  })) as unknown as OwnerRequest;
  await act(async () => root.render(<ConversationWorkLog request={request} messageId={"a".repeat(32)} active />));
  expect(Array.from(container.querySelectorAll(".conversation-work-log > p"), (item) => item.textContent)).toEqual([
    "3 tool observations recorded.",
    "Gmail search · Inbox → Family/School → Family/School",
  ]);
  expect(container.querySelector<HTMLDetailsElement>(".conversation-work-log-details")!.open).toBe(false);
  expect(Array.from(container.querySelectorAll("li"), (item) => item.textContent)).toEqual([
    "Searched Gmail · Inbox · Observation recorded",
    "Searched Gmail · Family/School · Observation recorded (2 times)",
  ]);
  expect(container.textContent).not.toContain("Gmail Inbox search");
  await act(async () => root.unmount());
});

it("does not infer a Gmail label on a work log without a recorded scope", async () => {
  const container = document.createElement("div"); const root = createRoot(container);
  const request = vi.fn(async () => ({ status: "completed", failure_code: null, notice: "May be incomplete.", events: [],
    activity: { recorded_action_count: 1, unconfirmed_effect_count: 0, pending_tool: false,
      latest: { tool_kind: "mail_search", outcome: "source_failed", effects: "not_reported" } },
  })) as unknown as OwnerRequest;
  await act(async () => root.render(<ConversationWorkLog request={request} messageId={"a".repeat(32)} active />));
  expect(container.textContent).toContain("Gmail search: could not be completed.");
  expect(container.textContent).not.toContain("Inbox");
  await act(async () => root.unmount());
});

it("opens when an existing request becomes active without closing when work ends", async () => {
  const container = document.createElement("div"); const root = createRoot(container);
  const request = vi.fn(async () => ({ status: "running", failure_code: null, notice: "May be incomplete.", events: [] })) as unknown as OwnerRequest;
  const render = (active: boolean) => root.render(<ConversationWorkLog request={request} messageId={"a".repeat(32)} active={active} />);
  await act(async () => render(false));
  expect(container.querySelector("details")!.open).toBe(false);
  await act(async () => render(true));
  expect(container.querySelector("details")!.open).toBe(true);
  await act(async () => render(false));
  expect(container.querySelector("details")!.open).toBe(true);
  await act(async () => { root.unmount(); });
});

it("offers only explicitly available recovery controls", () => {
  const container = document.createElement("div"); const root = createRoot(container);
  const review = vi.fn();
  act(() => root.render(<ConversationFailure message="Stopped" dismissed={false} onDismissedChange={() => {}} onReviewRecovery={review} />));
  const button = [...container.querySelectorAll("button")].find((item) => item.textContent === "Review request status");
  expect(button).toBeTruthy(); act(() => button!.click()); expect(review).toHaveBeenCalledOnce();
  expect(container.textContent).not.toContain("Open model settings");
  expect(container.textContent).toContain("check the relevant service or device before trying that change again");
  expect(container.textContent).not.toContain("The work log above");
  act(() => root.unmount());
});

it("opens recorded evidence when a model format failure is restored", async () => {
  const { ConversationTimelineEntry } = await import("./ConversationTimelineEntry");
  const container = document.createElement("div");
  const root = createRoot(container);
  const id = "f".repeat(32);
  const request = vi.fn(async () => ({ status: "blocked", failure_code: "model_response_invalid", notice: "May be incomplete.",
    model_parse_stages: ["arguments_invalid_json"],
    events: [{ label: "Local command", outcome: "Command timed out; effects are unconfirmed" }],
    activity: { recorded_action_count: 1, unconfirmed_effect_count: 1, pending_tool: false,
      outcome_counts: [{ tool_kind: "local_command", outcome: "timed_out", count: 1 }] },
  })) as unknown as OwnerRequest;
  await act(async () => root.render(<ConversationTimelineEntry message={{ id, role: "user", content: "Check the fixture" }}
    questions={[]} user="fixture" timezone="UTC" onDone={async () => {}} projectName="" memoize={false} renderMarkdown={false}
    failures={[{ messageId: id, failureCode: "model_response_invalid", dismissed: false }]}
    onFailureDismissedChange={() => {}} workLogRequest={request} />));
  const workLog = container.querySelector<HTMLDetailsElement>(".conversation-work-log")!;
  expect(workLog.open).toBe(true);
  expect(workLog.textContent).toContain("1 timed out");
  expect(workLog.textContent).toContain("cannot confirm the effects of some recorded actions");
  const technical = container.querySelector<HTMLDetailsElement>(".conversation-work-log-details")!;
  expect(technical.open).toBe(false);
  expect(technical.textContent).toContain("Tool arguments could not be decoded as JSON");
  expect(request).toHaveBeenCalledWith("experimental_owner_work_log", { message_id: id });
  await act(async () => root.unmount());
});

it("sends the failed request ID to recovery and matches the recovery destination", async () => {
  const { ConversationTimelineEntry } = await import("./ConversationTimelineEntry");
  const { OwnerRecovery, focusConversationRequest, focusOwnerRecovery } = await import("./OwnerRecoveryPanel");
  const id = "b".repeat(32);
  const container = document.createElement("div"); document.body.appendChild(container);
  const root = createRoot(container); const review = vi.fn();
  await act(async () => root.render(<><ConversationTimelineEntry message={{ id, role: "user", content: "Find my update" }} questions={[]} user="fixture" timezone="UTC" onDone={async () => {}} projectName="" memoize={false} renderMarkdown={false} failures={[{ messageId: id, failureCode: "time_limit", dismissed: false }]} onFailureDismissedChange={() => {}} onReviewRecovery={review} /><OwnerRecovery items={[{ message_id: id, prompt: "Find my update", status: "action_unconfirmed", can_abandon: false }]} stopping="" onStop={() => {}} onShow={() => {}} /></>));
  const button = [...container.querySelectorAll("button")].find((item) => item.textContent === "Review request status")!;
  act(() => button.click());
  expect(review).toHaveBeenCalledWith(id);
  expect(focusOwnerRecovery(id)).toBe(true);
  expect(document.activeElement?.id).toBe(`owner-recovery-${id}`);
  expect(focusConversationRequest(id)).toBe(true);
  expect(document.activeElement?.id).toBe(`owner-recovery-trigger-${id}`);
  expect(container.textContent).toContain("Check the relevant device or service before trying again.");
  await act(async () => root.unmount()); container.remove();
});

it.each([
  ["web_source", "source_failed", "timeout", "Web source: could not be completed. The request timed out."],
  ["web_search", "source_failed", "upstream_search_failed", "Web search: could not be completed. Upstream search engines failed."],
  ["web_search", "partial", undefined, "Web search: returned partial results because some search engines failed."],
])("reports a %s observation with outcome %s", async (tool_kind, outcome, detail, expected) => {
  const container = document.createElement("div"); const root = createRoot(container);
  const request = vi.fn(async () => ({ status: "blocked", failure_code: "source_unavailable", notice: "May be incomplete.", events: [],
    activity: { recorded_action_count: 1, unconfirmed_effect_count: 0, pending_tool: false, latest: { tool_kind, outcome, effects: "not_reported", detail } } })) as unknown as OwnerRequest;
  await act(async () => root.render(<ConversationWorkLog request={request} messageId={"c".repeat(32)} active />));
  expect(container.textContent).toContain(expected);
  expect(container.textContent).not.toContain("Read a web source");
  expect(container.textContent).not.toContain("changed anything");
  await act(async () => root.unmount());
});

it("explains when no recovery action is offered", () => {
  const container = document.createElement("div"); const root = createRoot(container);
  act(() => root.render(<ConversationFailure message="Stopped" dismissed={false} onDismissedChange={() => {}} />));
  expect(container.textContent).toContain("No recovery action is available here.");
  expect(container.textContent).not.toContain("work log above");
  act(() => root.unmount());
});

it("returns focus to the timeline if the originating recovery button is unavailable", async () => {
  const { focusConversationRequest } = await import("./OwnerRecoveryPanel");
  const timeline = document.createElement("div"); timeline.id = "conversation-timeline"; timeline.tabIndex = -1; document.body.appendChild(timeline);
  expect(focusConversationRequest("d".repeat(32))).toBe(true);
  expect(document.activeElement).toBe(timeline);
  timeline.remove();
});

it("loads recovery activity only for the selected request and handles unavailable logs", async () => {
  const { OwnerRecovery } = await import("./OwnerRecoveryPanel");
  const first = "e".repeat(32); const second = "f".repeat(32);
  const request = vi.fn(async (_method: string, args: { message_id: string }) => {
    if (args.message_id === second) throw new Error("unavailable");
    return { status: "blocked", failure_code: null, notice: "May be incomplete.", events: [],
      activity: { recorded_action_count: 1, unconfirmed_effect_count: 0, pending_tool: false,
        latest: { tool_kind: "web_search", outcome: "no_results", effects: "not_reported" } } };
  }) as unknown as OwnerRequest;
  const container = document.createElement("div"); document.body.appendChild(container); const root = createRoot(container);
  const items = [first, second].map((message_id) => ({ message_id, prompt: "Fixture", status: "action_unconfirmed", can_abandon: false }));
  await act(async () => root.render(<OwnerRecovery items={items} stopping="" onStop={() => {}} onShow={() => {}} workLogRequest={request} />));
  const logs = container.querySelectorAll<HTMLDetailsElement>(".conversation-work-log");
  expect(logs).toHaveLength(2); expect(request).not.toHaveBeenCalled();
  expect(logs[0].querySelector("summary")?.getAttribute("aria-labelledby")).toBe(`work-log-summary-${first} owner-recovery-prompt-${first}`);
  expect(logs[1].querySelector("summary")?.getAttribute("aria-labelledby")).toBe(`work-log-summary-${second} owner-recovery-prompt-${second}`);
  await act(async () => { logs[0].open = true; logs[0].dispatchEvent(new Event("toggle")); });
  expect(request).toHaveBeenCalledWith("experimental_owner_work_log", { message_id: first });
  expect(logs[0].textContent).toContain("Web search: no results were returned.");
  expect(logs[0].textContent).toContain("not source content or proof of an action’s effects");
  expect(logs[1].textContent).not.toContain("Web search: no results were returned.");
  await act(async () => { logs[1].open = true; logs[1].dispatchEvent(new Event("toggle")); });
  expect(request).toHaveBeenCalledWith("experimental_owner_work_log", { message_id: second });
  expect(logs[1].textContent).toContain("Work log is unavailable or not recorded");
  expect([...container.querySelectorAll("button")].every((button) => button.textContent !== "Retry")).toBe(true);
  await act(async () => root.unmount()); container.remove();
});

it("shows loading then empty activity, and omits the control without an authorized request", async () => {
  const { OwnerRecovery } = await import("./OwnerRecoveryPanel");
  const id = "1".repeat(32); const item = { message_id: id, prompt: "Fixture", status: "failed", can_abandon: false };
  const container = document.createElement("div"); const root = createRoot(container);
  let resolve!: (value: unknown) => void;
  const request = vi.fn(() => new Promise((done) => { resolve = done; })) as unknown as OwnerRequest;
  await act(async () => root.render(<OwnerRecovery items={[item]} stopping="" onStop={() => {}} onShow={() => {}} />));
  expect(container.querySelector(".conversation-work-log")).toBeNull();
  await act(async () => root.render(<OwnerRecovery items={[item]} stopping="" onStop={() => {}} onShow={() => {}} workLogRequest={request} />));
  const disclosure = container.querySelector<HTMLDetailsElement>(".conversation-work-log")!;
  await act(async () => { disclosure.open = true; disclosure.dispatchEvent(new Event("toggle")); });
  expect(disclosure.textContent).toContain("Checking recorded work");
  await act(async () => resolve({ status: "blocked", failure_code: null, notice: "May be incomplete.", events: [], activity: { recorded_action_count: 0, unconfirmed_effect_count: 0, pending_tool: false, latest: null } }));
  expect(disclosure.textContent).toContain("No tool observations were recorded for this request.");
  await act(async () => root.unmount());
});

it("does not equate a command exit with the request's outcome", async () => {
  const container = document.createElement("div"); const root = createRoot(container);
  const request = vi.fn(async () => ({ status: "running", failure_code: null, notice: "May be incomplete.", events: [],
    activity: { recorded_action_count: 1, unconfirmed_effect_count: 1, pending_tool: false, latest: { tool_kind: "local_command", outcome: "exit_nonzero", effects: "unconfirmed" } } })) as unknown as OwnerRequest;
  await act(async () => root.render(<ConversationWorkLog request={request} messageId={"2".repeat(32)} active />));
  expect(container.textContent).toContain("what that means for this request is unknown");
  expect(container.textContent).toContain("cannot confirm the effects of some recorded actions");
  await act(async () => root.unmount());
});

it("drafts a question about the matching request without sending or overwriting an existing draft", async () => {
  const { ConversationTimelineEntry } = await import("./ConversationTimelineEntry");
  const { draftQuestionAboutRequest } = await import("./conversationFollowup");
  const id = "3".repeat(32); const container = document.createElement("div"); const root = createRoot(container);
  let draft = "My existing draft";
  const onDraftQuestion = vi.fn((_id: string, content: string) => { draft = draftQuestionAboutRequest(draft, content); });
  await act(async () => root.render(<ConversationTimelineEntry message={{ id, role: "user", content: "First line\nSecond line" }} questions={[]} user="fixture" timezone="UTC" onDone={async () => {}} projectName="" memoize={false} renderMarkdown={false} failures={[{ messageId: id, failureCode: "time_limit", dismissed: false }]} onFailureDismissedChange={() => {}} onDraftQuestion={onDraftQuestion} />));
  const button = [...container.querySelectorAll("button")].find((item) => item.textContent === "Reference this failed request in draft")!;
  act(() => button.click());
  expect(onDraftQuestion).toHaveBeenCalledWith(id, "First line\nSecond line", undefined);
  expect(draft).toBe("My existing draft\n\nI have a question about this earlier request text:\n\n> First line\n> Second line");
  act(() => button.click());
  expect(draft).toBe("My existing draft\n\nI have a question about this earlier request text:\n\n> First line\n> Second line");
  await act(async () => root.unmount());
});

it("opens and focuses only the matching request's recorded activity", async () => {
  const { ConversationTimelineEntry } = await import("./ConversationTimelineEntry");
  const id = "4".repeat(32); const container = document.createElement("div"); document.body.appendChild(container); const root = createRoot(container);
  const request = vi.fn(async () => ({ status: "blocked", failure_code: null, notice: "May be incomplete.", events: [] })) as unknown as OwnerRequest;
  await act(async () => root.render(<ConversationTimelineEntry message={{ id, role: "user", content: "Fixture request" }} questions={[]} user="fixture" timezone="UTC" onDone={async () => {}} projectName="" memoize={false} renderMarkdown={false} failures={[{ messageId: id, failureCode: "time_limit", dismissed: false }]} onFailureDismissedChange={() => {}} workLogRequest={request} />));
  const details = container.querySelector<HTMLDetailsElement>(`#conversation-work-log-${id}`)!;
  expect(details.open).toBe(false); expect(request).not.toHaveBeenCalled();
  const button = [...container.querySelectorAll("button")].find((item) => item.textContent === "Review recorded activity")!;
  await act(async () => { button.click(); details.dispatchEvent(new Event("toggle")); });
  expect(details.open).toBe(true); expect(document.activeElement).toBe(details.querySelector("summary"));
  expect(request).toHaveBeenCalledWith("experimental_owner_work_log", { message_id: id });
  await act(async () => root.unmount()); container.remove();
});

it("routes each failure card to its own log and reports unavailable evidence", async () => {
  const { ConversationTimelineEntry } = await import("./ConversationTimelineEntry");
  const ids = ["5".repeat(32), "6".repeat(32)]; const container = document.createElement("div"); document.body.appendChild(container); const root = createRoot(container);
  const request = vi.fn(async () => { throw new Error("unavailable"); }) as unknown as OwnerRequest;
  await act(async () => root.render(<>{ids.map((id) => <ConversationTimelineEntry key={id} message={{ id, role: "user", content: `Request ${id[0]}` }} questions={[]} user="fixture" timezone="UTC" onDone={async () => {}} projectName="" memoize={false} renderMarkdown={false} failures={[{ messageId: id, failureCode: "time_limit", dismissed: false }]} onFailureDismissedChange={() => {}} workLogRequest={request} />)}</>));
  const logs = ids.map((id) => container.querySelector<HTMLDetailsElement>(`#conversation-work-log-${id}`)!);
  const buttons = [...container.querySelectorAll("button")].filter((item) => item.textContent === "Review recorded activity");
  await act(async () => { buttons[1].click(); logs[1].dispatchEvent(new Event("toggle")); });
  expect(logs[0].open).toBe(false); expect(logs[1].open).toBe(true);
  expect(request).toHaveBeenCalledWith("experimental_owner_work_log", { message_id: ids[1] });
  expect(request).not.toHaveBeenCalledWith("experimental_owner_work_log", { message_id: ids[0] });
  expect(logs[1].textContent).toContain("Work log is unavailable or not recorded");
  await act(async () => root.unmount()); container.remove();
});

it("attributes bounded intent only to a running pending reservation", async () => {
  const container = document.createElement("div"); const root = createRoot(container);
  let status = "running";
  const request = vi.fn(async () => ({ status, failure_code: null, notice: "May be incomplete.", events: [],
    activity: { recorded_action_count: 0, unconfirmed_effect_count: 0, pending_tool: true, pending_intent: "check_state", latest: null } })) as unknown as OwnerRequest;
  await act(async () => root.render(<ConversationWorkLog request={request} messageId={"7".repeat(32)} active />));
  expect(container.textContent).toContain("Alphonse says it plans to check a state. A tool request was recorded; whether it ran is unconfirmed.");
  status = "blocked";
  await act(async () => root.render(<ConversationWorkLog request={request} messageId={"7".repeat(32)} active={false} />));
  expect(container.textContent).not.toContain("plans to check a state");
  expect(container.textContent).toContain("whether it ran is unconfirmed");
  await act(async () => root.unmount());
});

it("does not replace newer activity with an older poll that finishes late", async () => {
  vi.useFakeTimers();
  const container = document.createElement("div"); document.body.appendChild(container); const root = createRoot(container);
  const pending: Array<(value: unknown) => void> = [];
  const request = vi.fn(() => new Promise((resolve) => pending.push(resolve))) as unknown as OwnerRequest;
  try {
    await act(async () => root.render(<ConversationWorkLog request={request} messageId={"8".repeat(32)} active />));
    await act(async () => vi.advanceTimersByTime(2000));
    expect(pending).toHaveLength(2);
    await act(async () => pending[1]({ status: "blocked", failure_code: "time_limit", notice: "May be incomplete.", events: [],
      activity: { recorded_action_count: 0, unconfirmed_effect_count: 0, pending_tool: false, pending_intent: null, latest: null } }));
    expect(container.textContent).toContain("No tool observations were recorded for this request.");
    await act(async () => pending[0]({ status: "running", failure_code: null, notice: "May be incomplete.", events: [],
      activity: { recorded_action_count: 0, unconfirmed_effect_count: 0, pending_tool: true, pending_intent: "check_state", latest: null } }));
    expect(container.textContent).not.toContain("plans to check a state");
    expect(container.textContent).not.toContain("whether it ran is unconfirmed");
  } finally {
    await act(async () => root.unmount()); container.remove(); vi.useRealTimers();
  }
});

it("summarizes mixed command outcomes without interpreting their purpose or losing chronology", async () => {
  const container = document.createElement("div"); const root = createRoot(container);
  const events = ["exit 1", "exit 0", "timed out", "exit 1", "unknown", "exit 0"].map((outcome) => ({ label: "Local command", outcome }));
  const request = vi.fn(async () => ({ status: "running", failure_code: null, notice: "May be incomplete.", events,
    activity: { recorded_action_count: 6, unconfirmed_effect_count: 6, pending_tool: false,
      outcome_counts: [{ tool_kind: "local_command", outcome: "exit_nonzero", count: 2 }, { tool_kind: "local_command", outcome: "exit_zero", count: 2 }, { tool_kind: "local_command", outcome: "timed_out", count: 1 }, { tool_kind: "local_command", outcome: "unknown", count: 1 }],
      latest: { tool_kind: "local_command", outcome: "exit_zero", effects: "unconfirmed" } } })) as unknown as OwnerRequest;
  await act(async () => root.render(<ConversationWorkLog request={request} messageId={"9".repeat(32)} active />));
  expect(container.textContent).toContain("Local commands: 2 returned a code that can indicate a problem; 2 reported a normal command exit; 1 timed out; 1 had an unknown outcome. Some commands use these codes for other reasons. They do not establish what happened with your request.");
  expect(container.textContent).toContain("cannot confirm the effects of some recorded actions");
  expect([...container.querySelectorAll(".conversation-work-log-details li")].map((item) => item.textContent)).toEqual(events.map((event) => `Local command · ${event.outcome}`));
  expect(container.textContent).not.toContain("request failed");
  await act(async () => root.unmount());
});

it("quotes text without claiming to distinguish identical prior requests", async () => {
  const { draftQuestionAboutRequest } = await import("./conversationFollowup");
  const first = draftQuestionAboutRequest("", "Same question");
  const second = draftQuestionAboutRequest("", "Same question");
  expect(first).toBe(second);
  expect(first).toBe("I have a question about this earlier request text:\n\n> Same question");
  expect(first).not.toContain("failed attempt");
});

it.each([
  ["en-US", "A source reported a pending result.", "The latest check added no new evidence.", "en"],
  ["es-MX", "Una fuente informó que el resultado sigue pendiente.", "La última comprobación no aportó evidencia nueva.", "es"],
])("announces bound read status outside the work log in %s", async (locale, waiting, unchanged, language) => {
  vi.useFakeTimers();
  const localeSpy = vi.spyOn(navigator, "language", "get").mockReturnValue(locale);
  const container = document.body.appendChild(document.createElement("div"));
  const root = createRoot(container);
  let progress = "source_pending";
  const request = vi.fn(async () => ({
    status: "running", failure_code: null, notice: "Recorded evidence.", events: [],
    activity: { recorded_action_count: 1, unconfirmed_effect_count: 0, pending_tool: false, progress },
  })) as unknown as OwnerRequest;
  const render = (active: boolean) => root.render(<ConversationWorkLog request={request} messageId={"4".repeat(32)} active={active} />);
  try {
    await act(async () => render(true));
    const status = () => container.querySelector<HTMLElement>('[role="status"]');
    expect(status()?.textContent).toBe(waiting);
    expect(status()?.lang).toBe(language);
    await act(async () => {
      const details = container.querySelector("details")!;
      details.open = false;
      details.dispatchEvent(new Event("toggle"));
    });
    expect(container.querySelector("details")?.open).toBe(false);
    expect(status()?.closest("details")).toBeNull();
    expect(container.textContent).not.toContain("whether it ran is unconfirmed");

    progress = "unchanged";
    await act(async () => { await vi.advanceTimersByTimeAsync(2000); });
    expect(status()?.textContent).toBe(unchanged);

    progress = "<PRIVATE Study prose>";
    await act(async () => { await vi.advanceTimersByTimeAsync(2000); });
    expect(status()).toBeNull();
    expect(container.textContent).not.toContain("PRIVATE");

    progress = "source_pending";
    await act(async () => { await vi.advanceTimersByTimeAsync(2000); });
    expect(status()?.textContent).toBe(waiting);
    await act(async () => render(false));
    expect(status()).toBeNull();
  } finally {
    await act(async () => root.unmount());
    container.remove();
    localeSpy.mockRestore();
    vi.useRealTimers();
  }
});

it("clears read status when switching the original turn before the next poll returns", async () => {
  const container = document.body.appendChild(document.createElement("div"));
  const root = createRoot(container);
  const first = "5".repeat(32);
  const next = "6".repeat(32);
  const request = vi.fn(async (_method: string, { message_id }: { message_id: string }) => {
    if (message_id === first) return {
      status: "running", failure_code: null, notice: "Recorded evidence.", events: [],
      activity: { recorded_action_count: 1, unconfirmed_effect_count: 0, pending_tool: false, progress: "source_pending" },
    };
    return new Promise(() => {});
  }) as unknown as OwnerRequest;
  try {
    await act(async () => root.render(<ConversationWorkLog request={request} messageId={first} active />));
    expect(container.querySelector('[role="status"]')).not.toBeNull();
    await act(async () => root.render(<ConversationWorkLog request={request} messageId={next} active />));
    expect(container.querySelector('[role="status"]')).toBeNull();
  } finally {
    await act(async () => root.unmount());
    container.remove();
  }
});

it.each([
  ["en-US", "Steps that could not proceed", "The change needed a current clock check."],
  ["es-MX", "Pasos que no pudieron continuar", "El cambio requería comprobar la hora actual."],
])("shows grouped safe recovery reasons in %s without losing other work", async (locale, heading, clock) => {
  const container = document.body.appendChild(document.createElement("div"));
  const root = createRoot(container);
  const language = vi.spyOn(navigator, "language", "get").mockReturnValue(locale);
  const request = vi.fn(async () => ({ status: "completed", failure_code: null, notice: "May be incomplete.",
    events: [{ label: "Clock check", outcome: "Observation recorded" }],
    recovery_refusals: ["owner_clock", "owner_clock", "private-model-text", "answer_not_verified"],
  })) as unknown as OwnerRequest;
  try {
    await act(async () => root.render(<ConversationWorkLog request={request} messageId={"8".repeat(32)} active />));
    const recovery = container.querySelector("section")!;
    expect(recovery.getAttribute("aria-label")).toBe(heading);
    expect(recovery.querySelectorAll("li")).toHaveLength(2);
    expect(recovery.textContent).toContain(clock);
    expect(container.textContent).toContain("Observation recorded");
    expect(container.textContent).not.toContain("private-model-text");
  } finally {
    await act(async () => root.unmount());
    language.mockRestore();
    container.remove();
  }
});

it.each([
  ["en-US", "Check the device’s current state before deciding whether to repeat the action.", "en"],
  ["es-MX", "Revisa el estado actual del dispositivo antes de decidir si repites la acción.", "es"],
])("shows the authorized device-state check outside the collapsed work log in %s", async (locale, instruction, language) => {
  const localeSpy = vi.spyOn(navigator, "language", "get").mockReturnValue(locale);
  const container = document.body.appendChild(document.createElement("div"));
  const root = createRoot(container);
  const request = vi.fn() as unknown as OwnerRequest;
  const render = (actionRecovery?: "check_device_state") => root.render(
    <ConversationWorkLog request={request} messageId={"a".repeat(32)} active={false} actionRecovery={actionRecovery} />);
  try {
    await act(async () => render("check_device_state"));
    const note = container.querySelector<HTMLElement>('[role="note"]');
    expect(note?.textContent).toBe(instruction);
    expect(note?.lang).toBe(language);
    expect(note?.closest("details")).toBeNull();
    expect(container.querySelector("details")?.open).toBe(false);
    expect(container.querySelector("button")).toBeNull();
    expect(request).not.toHaveBeenCalled();

    await act(async () => render());
    expect(container.querySelector('[role="note"]')).toBeNull();
  } finally {
    await act(async () => root.unmount());
    container.remove();
    localeSpy.mockRestore();
  }
});

it("distinguishes verified Settings evidence from a provider's live response", async () => {
  const container = document.createElement("div");
  const root = createRoot(container);
  const receipt = { label: "Read enabled integration settings", outcome: "Configuration read. Provider health requires a separate check" };
  let events = [receipt];
  const request = vi.fn(async () => ({ status: "completed", failure_code: null, notice: "Recorded evidence.", events })) as unknown as OwnerRequest;
  const render = (historyRevision: number) => root.render(<ConversationWorkLog request={request} messageId={"a".repeat(32)} historyRevision={historyRevision} revealFailure active={false} />);
  const card = () => container.querySelector(".conversation-evidence");
  const hint = () => container.querySelector(".conversation-evidence-summary")?.textContent;
  const statuses = () => [...(card()?.querySelectorAll(".conversation-evidence-status") ?? [])].map((status) => status.textContent);

  try {
    await act(async () => render(0));
    expect(hint()).toBe("Settings read");
    expect(card()?.textContent).toContain("This conversation");
    expect(statuses()).toEqual(["Read", "Unchecked"]);
    expect(card()?.textContent).not.toContain("Available");
    expect(card()?.querySelector("button, a")).toBeNull();

    events = [receipt, { label: "MCP connection check", outcome: "Server returned a tool catalog" }];
    await act(async () => render(1));
    expect(hint()).toBe("Live check");
    expect(statuses()).toEqual(["Read", "Unchecked", "Checked"]);
    expect(card()?.textContent).toContain("The Settings read did not test any provider connection.");
    expect(card()?.textContent).toContain("The server returned its list of tools during this request.");

    events = [{ ...receipt, outcome: "Settings read could not be verified" }, { label: "MCP connection check", outcome: "Connection check failed" }];
    await act(async () => render(2));
    expect(hint()).toBe("Check failed");
    expect(statuses()).toEqual(["Unverified", "Check failed"]);
    expect(card()?.querySelector("button, a")).toBeNull();
  } finally {
    await act(async () => root.unmount());
  }
});

it.each([
  ["The tool did not run because its prerequisites or access checks did not pass", "Did not run", "Tool did not run"],
  ["The check failed", "Failed", "Check failed"],
  ["Source reported a pending result", "Pending", "Source reported pending"],
  ["The action may have run. Its effect is unconfirmed", "Unconfirmed", "Effect unconfirmed"],
])("shows the exact scope of the host receipt %s", async (outcome, expectedStatus, expectedHint) => {
  const container = document.createElement("div");
  const root = createRoot(container);
  const request = vi.fn(async () => ({ status: "completed", failure_code: null, notice: "Recorded evidence.", events: [{ label: "Tool action", outcome }] })) as unknown as OwnerRequest;
  try {
    await act(async () => root.render(<ConversationWorkLog request={request} messageId={"c".repeat(32)} revealFailure active={false} />));
    expect(container.querySelector(".conversation-evidence-status")?.textContent).toBe(expectedStatus);
    expect(container.querySelector(".conversation-evidence-summary")?.textContent).toBe(expectedHint);
    expect(container.querySelector(".conversation-evidence")?.textContent).not.toMatch(/Delivered|Queued|Granted/);
    expect(container.querySelector(".conversation-evidence button, .conversation-evidence a")).toBeNull();
  } finally {
    await act(async () => root.unmount());
  }
});

it("keeps cancellation separate from evidence about whether an action ran", async () => {
  const container = document.createElement("div");
  const root = createRoot(container);
  const request = vi.fn(async () => ({ status: "cancelled", failure_code: null, notice: "Recorded evidence.",
    events: [{ label: "Tool action", outcome: "The action may have run. Its effect is unconfirmed" }],
    activity: { recorded_action_count: 1, unconfirmed_effect_count: 1, pending_tool: true },
  })) as unknown as OwnerRequest;
  try {
    await act(async () => root.render(<ConversationWorkLog request={request} messageId={"d".repeat(32)} revealFailure active={false} />));
    expect(container.querySelector(".conversation-evidence-summary")?.textContent).toBe("Cancelled");
    const card = container.querySelector(".conversation-evidence");
    expect(card?.textContent).toContain("This request was cancelled.");
    expect(card?.textContent).toContain("An action may have run.");
    expect(card?.textContent).not.toContain("Tool request");
  } finally {
    await act(async () => root.unmount());
  }
});

it("preserves focus while expiring a receipt and renders only generic withheld evidence", async () => {
  const container = document.body.appendChild(document.createElement("div"));
  const root = createRoot(container);
  let resolveRefresh: (result: unknown) => void = () => {};
  const refresh = new Promise((resolve) => { resolveRefresh = resolve; });
  const request = vi.fn().mockResolvedValueOnce({ status: "completed", failure_code: null, notice: "Recorded evidence.",
    events: [{ label: "MCP connection check", outcome: "Server returned a tool catalog" }],
  }).mockReturnValue(refresh) as unknown as OwnerRequest;
  const render = (historyRevision: number) => root.render(<ConversationWorkLog request={request} messageId={"e".repeat(32)} historyRevision={historyRevision} revealFailure active={false} />);

  try {
    await act(async () => render(0));
    const summary = container.querySelector("summary")!;
    const details = container.querySelector<HTMLDetailsElement>(".conversation-work-log-details")!;
    details.open = true;
    details.querySelector("summary")?.focus();
    expect(container.querySelector(".conversation-evidence-status")?.textContent).toBe("Checked");
    await act(async () => render(1));
    expect(container.querySelector("summary")).toBe(summary);
    expect(document.activeElement).toBe(details.querySelector("summary"));
    expect(container.querySelector(".conversation-evidence")).toBeNull();
    expect(container.textContent).not.toContain("Server returned a tool catalog");

    await act(async () => resolveRefresh({ status: "completed", failure_code: null, notice: "Recorded evidence.",
      events: [{ label: "Private provider", outcome: "Earlier evidence is unavailable", gmail_label: "Private channel" }],
      activity: { recorded_action_count: 1, unconfirmed_effect_count: 0, pending_tool: false,
        latest: { tool_kind: "mail_search", outcome: "source_withheld", effects: "not_reported", gmail_label: "Private label" } },
    }));
    expect(document.activeElement).toBe(details.querySelector("summary"));
    expect(container.querySelector(".conversation-evidence-summary")?.textContent).toBe("Evidence withheld");
    expect(container.querySelector(".conversation-evidence-status")?.textContent).toBe("Withheld");
    expect(container.textContent).not.toMatch(/Private|MCP connection|tool catalog/);
    expect(container.querySelector(".conversation-evidence button, .conversation-evidence a")).toBeNull();
  } finally {
    await act(async () => root.unmount());
    container.remove();
  }
});

it("does not derive a receipt from generic technical labels or prose", async () => {
  const container = document.createElement("div");
  const root = createRoot(container);
  const request = vi.fn(async () => ({ status: "completed", failure_code: null, notice: "Recorded evidence.", events: [
    { label: "Checked Google Calendar", outcome: "Observation recorded" },
    { label: "Read enabled integration settings", outcome: "Configured, available, and checked" },
    { label: "MCP connection check", outcome: "Connected and delivered to a household member" },
  ] })) as unknown as OwnerRequest;
  try {
    await act(async () => root.render(<ConversationWorkLog request={request} messageId={"f".repeat(32)} revealFailure active={false} />));
    expect(container.querySelector(".conversation-evidence")).toBeNull();
    expect(container.querySelector(".conversation-evidence-summary")).toBeNull();
    expect(container.textContent).toContain("Recorded work is available in technical details.");
  } finally {
    await act(async () => root.unmount());
  }
});

const scheduled = { run_at: "2026-12-16T12:00:00+00:00", timezone: "America/Mexico_City", status: "active" };
it.each([
  ["en-US", { ...scheduled, action: "once" }, "Saved a one-time task for Dec 16, 2026 at 6:00 AM (America/Mexico_City)."],
  ["en-US", { ...scheduled, action: "daily", status: "cancelled" }, "Saved a daily task starting Dec 16, 2026 at 6:00 AM (America/Mexico_City). Later cancelled."],
  ["es-MX", { ...scheduled, action: "daily" }, "Se programó una tarea diaria desde el 16"],
  ["en-US", { action: "logged", completed_on: "2026-12-16" }, "Logged completion for Dec 16, 2026."],
  ["es-MX", { action: "already_logged", completed_on: "2026-12-16" }, "ya estaba registrada."],
  ["en-US", { action: "cancelled", execution_may_have_started: true }, "Task cancelled. A run may already have started."],
  ["es-MX", { action: "cancelled", execution_may_have_started: false }, "Se canceló la tarea."],
] as const)("shows verified schedule changes outside technical details in %s", async (locale, change, expected) => {
  const container = document.createElement("div");
  const root = createRoot(container);
  const language = vi.spyOn(navigator, "language", "get").mockReturnValue(locale);
  const request = vi.fn(async () => ({ status: "completed", failure_code: null, notice: "",
    events: [{ label: "Schedule change", outcome: "Save receipt", schedule_change: { ...change, prompt: "PRIVATE" } }],
    activity: { recorded_action_count: 3, unconfirmed_effect_count: 0, pending_tool: false,
      latest: { tool_kind: "schedule_change", outcome: change.action, effects: "verified" } },
  })) as unknown as OwnerRequest;
  try {
    await act(async () => root.render(<ConversationWorkLog request={request} messageId={"a".repeat(32)} active />));
    expect(container.querySelector(".conversation-work-log > p[lang]")?.textContent).toContain(expected);
    expect(container.textContent).not.toContain("PRIVATE");
    expect(container.textContent).not.toContain("Tool: an observation was recorded");
  } finally {
    await act(async () => root.unmount());
    language.mockRestore();
  }
});

it("withholds changed or malformed scheduling evidence without inferring a save", async () => {
  const rootNode = document.createElement("div");
  const root = createRoot(rootNode);
  const request = vi.fn(async () => ({ status: "completed", failure_code: null, notice: "",
    events: [
      { label: "Schedule change", outcome: "Earlier evidence is unavailable", schedule_change: { ...scheduled, action: "daily" } },
      { label: "Schedule change", outcome: "Observation recorded", schedule_change: { ...scheduled, action: "daily", timezone: "PRIVATE" } },
      { label: "Schedule change", outcome: "Observation recorded", schedule_change: { action: "logged", completed_on: "2026-02-31" } },
    ] })) as unknown as OwnerRequest;
  await act(async () => root.render(<ConversationWorkLog request={request} messageId={"b".repeat(32)} active />));
  expect(rootNode.textContent).not.toMatch(/PRIVATE|Saved a daily|Logged completion/);
  await act(async () => root.unmount());
});

it.each([["en-US", "Request cancelled"], ["es-MX", "Solicitud cancelada"]])(
  "keeps confirmed cancellation on its own request in %s and preserves conflicting action evidence",
  async (locale, label) => {
    const { ConversationTimelineEntry } = await import("./ConversationTimelineEntry");
    const language = vi.spyOn(navigator, "language", "get").mockReturnValue(locale);
    const container = document.createElement("div");
    const root = createRoot(container);
    const id = "d".repeat(32);
    const render = (failure_code?: string, active = false) => act(async () => {
      root.render(<ConversationTimelineEntry
        message={{ id, role: "user", source: "desktop", content: "Check the gate", failure_code }}
        questions={[]} user="fixture" timezone="UTC" onDone={async () => {}} projectName=""
        memoize={false} renderMarkdown={false} showFailureRecovery active={active}
        failures={[{ messageId: id, failureCode: "cancelled", dismissed: false }]}
        onFailureDismissedChange={() => {}} />);
    });
    try {
      await render("cancelled");
      expect(container.querySelector('[role="status"]')?.textContent).toBe(label);
      expect(container.textContent?.split(label)).toHaveLength(2);
      expect(container.querySelector(".conversation-failure")).toBeNull();
      // An older restore may have the same ID without a terminal outcome.
      await render();
      expect(container.textContent).not.toContain(label);
      expect(container.querySelector(".conversation-failure")).toBeNull();
      await render("action_unconfirmed");
      expect(container.textContent).not.toContain(label);
      expect(container.querySelector(".conversation-failure")).not.toBeNull();
      await render("cancelled", true);
      expect(container.textContent).not.toContain(label);
    } finally {
      await act(async () => root.unmount());
      language.mockRestore();
    }
  },
);
