// @vitest-environment jsdom
import { act } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, describe, expect, it, vi } from "vitest";
import { McpIntegrations } from "./McpIntegrations";

const { request } = vi.hoisted(() => ({ request: vi.fn() }));
vi.mock("./api", () => ({ daemonRequest: request }));
(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const endpoint = "https://public.example/mcp";
const tools = [
  { name: "lookup", title: "Look up a reference", description: "Read the library.", read_only: true },
  { name: "publish", title: "Publish a reference", description: "Change the library.", read_only: false },
];

afterEach(() => { request.mockReset(); });

describe("MCP setup review", () => {
  it("waits for explicit selection and commits only the read tool selected by the admin", async () => {
    request.mockImplementation(async (_method, { action }) => {
      if (action === "list") return { servers: [] };
      if (action === "prepare") return { id: "draft-id", stage: "review", auth: "public", name: "Library", endpoint, tools, enabled_tools: [] };
      if (action === "commit") return { id: "server-id", status: "connected", auth: "public", name: "Library", endpoint, tools, enabled_tools: ["lookup"], revision: 1 };
      throw new Error("Unexpected MCP action");
    });
    const fixture = document.body.appendChild(document.createElement("div"));
    const root = createRoot(fixture);
    const button = (label: string) => [...fixture.querySelectorAll("button")].find(item => item.textContent === label)!;
    try {
      await act(async () => root.render(<McpIntegrations active
        setupRequest={{ endpoint, requestId: "conversation-1" }} renderOverview={start => start} />));
      expect(fixture.querySelector<HTMLInputElement>("input[type=url]")?.value).toBe(endpoint);
      await act(async () => button("Check endpoint").click());
      expect(document.activeElement?.textContent).toBe("Review tool access");
      expect(fixture.textContent).toContain("Write unavailable");
      expect(button("Add server").disabled).toBe(true);
      const readChoices = fixture.querySelectorAll<HTMLInputElement>("input[type=checkbox]");
      expect(readChoices).toHaveLength(1);
      expect(readChoices[0].checked).toBe(false);
      expect(request).not.toHaveBeenCalledWith("mcp_management", expect.objectContaining({ action: "commit" }));
      await act(async () => readChoices[0].click());
      await act(async () => button("Add server").click());
      expect(fixture.textContent).toContain("Library added.");
      expect(request).toHaveBeenCalledWith("mcp_management", { action: "commit", values: { draft_id: "draft-id", tool_names: ["lookup"] } });
    } finally {
      await act(async () => root.unmount());
      fixture.remove();
    }
  });

  it("cancels an existing draft before returning to Conversation", async () => {
    const draft = { id: "draft-id", stage: "signin", auth: "oauth", name: "Library", endpoint, tools: [], enabled_tools: [] };
    request.mockImplementation(async (_method, { action }) => {
      if (action === "list") return { servers: [] };
      if (action === "prepare" || action === "open_signin") return draft;
      if (action === "cancel") return {};
      throw new Error("Unexpected MCP action");
    });
    const onCancel = vi.fn();
    const fixture = document.body.appendChild(document.createElement("div"));
    const root = createRoot(fixture);
    const button = (label: string) => [...fixture.querySelectorAll("button")].find(item => item.textContent === label)!;
    try {
      await act(async () => root.render(<McpIntegrations active
        setupRequest={{ endpoint, requestId: "conversation-2" }} renderOverview={start => start} onCancelSetup={onCancel} />));
      await act(async () => button("Check endpoint").click());
      expect(fixture.textContent).toContain("Sign in to Library");
      expect(request).not.toHaveBeenCalledWith("mcp_management", expect.objectContaining({ action: "open_signin" }));
      await act(async () => button("Open browser to sign in").click());
      expect(fixture.textContent).toContain("Waiting for sign-in");
      await act(async () => button("Cancel").click());
      expect(request).toHaveBeenCalledWith("mcp_management", { action: "cancel", values: { draft_id: "draft-id" } });
      expect(onCancel).toHaveBeenCalledOnce();
      expect(fixture.textContent).toContain("MCP servers");
    } finally {
      await act(async () => root.unmount());
      fixture.remove();
    }
  });
});
