// @vitest-environment jsdom
import { act } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, describe, expect, it, vi } from "vitest";
import { McpIntegrations } from "./McpIntegrations";

const { request } = vi.hoisted(() => ({ request: vi.fn() }));
vi.mock("./api", () => ({ daemonRequest: request }));
(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const endpoint = "https://public.example/mcp";
const fixtureToken = "disposable-mcp-test-token";
const tools = [
  { name: "lookup", title: "Look up a reference", description: "Read the library.", read_only: true },
  { name: "publish", title: "Publish a reference", description: "Change the library.", read_only: false, selectable: true },
  { name: "import", title: "Import references", description: "Import a batch.", read_only: false, selectable: false },
];

afterEach(() => { request.mockReset(); });

describe("MCP setup review", () => {
  it("refreshes a saved catalog, discards cancelled choices and applies only the reviewed selection", async () => {
    const server = { id: "server-id", status: "connected", auth: "bearer", name: "Library", endpoint,
      tools: [tools[1]], enabled_tools: ["publish"], revision: 2 };
    request.mockImplementation(async (_method, { action, values }) => {
      if (action === "list") return { servers: [server] };
      if (action === "refresh_tools") return { ...server, id: "draft-id", stage: "review", tools };
      if (action === "cancel") return {};
      if (action === "commit") return { ...server, tools, enabled_tools: values.tool_names, revision: 3 };
      throw new Error("Unexpected MCP action");
    });
    const fixture = document.body.appendChild(document.createElement("div"));
    const root = createRoot(fixture);
    const button = (label: string) => [...fixture.querySelectorAll("button")].find(item => item.textContent === label)!;
    const choices = () => [...fixture.querySelectorAll<HTMLInputElement>("input[type=checkbox]")];
    try {
      await act(async () => root.render(<McpIntegrations active renderOverview={start => start} />));
      await act(async () => button("Manage").click());
      request.mockRejectedValueOnce(new Error("McpError: mcp_endpoint_timeout"));
      await act(async () => button("Refresh tools").click());
      expect(fixture.querySelector("[role=alert]")?.textContent).toContain("This refresh didn’t change tool access.");
      expect(fixture.textContent).toContain(tools[1].title);
      expect(fixture.textContent).not.toContain(tools[0].title);
      await act(async () => button("Refresh tools").click());
      expect(request).toHaveBeenLastCalledWith("mcp_management", { action: "refresh_tools", values: {
        server_id: "server-id", revision: 2,
      } });
      expect(fixture.querySelector("input[type=password]")).toBeNull();
      expect(choices().map(choice => choice.checked)).toEqual([false, true, false]);
      await act(async () => choices()[0].click());
      await act(async () => button("Cancel").click());
      expect(request).toHaveBeenLastCalledWith("mcp_management", { action: "cancel", values: { draft_id: "draft-id" } });
      expect(fixture.textContent).not.toContain(tools[0].title);
      await act(async () => button("Refresh tools").click());
      expect(choices()[0].checked).toBe(false);
      await act(async () => choices()[0].click());
      await act(async () => choices()[1].click());
      await act(async () => button("Save tool access").click());
      expect(request).toHaveBeenLastCalledWith("mcp_management", { action: "commit", values: {
        draft_id: "draft-id", tool_names: ["lookup"],
      } });
      expect(fixture.textContent).toContain("Tool access saved.");
      expect(fixture.querySelector(".mcp-tool-row .mcp-status")?.textContent).toBe("Enabled");
    } finally {
      await act(async () => root.unmount());
      fixture.remove();
    }
  });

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
      expect(request).toHaveBeenCalledWith("mcp_management", { action: "prepare", values: { endpoint, display_name: "" } });
      expect(document.activeElement?.textContent).toBe("Review tool access");
      expect(button("Add server").disabled).toBe(true);
      const choices = [...fixture.querySelectorAll<HTMLInputElement>("input[type=checkbox]")];
      expect(choices.map(choice => choice.disabled)).toEqual([false, false, true]);
      expect(choices.map(choice => choice.checked)).toEqual([false, false, false]);
      expect(choices.map(choice => document.getElementById(choice.getAttribute("aria-describedby")!)?.textContent))
        .toEqual(["Read-only", "Can make changes", "Unsupported inputs"]);
      expect(request).not.toHaveBeenCalledWith("mcp_management", expect.objectContaining({ action: "commit" }));
      await act(async () => choices[0].click());
      await act(async () => button("Add server").click());
      expect(fixture.textContent).toContain("Library added.");
      expect(request).toHaveBeenCalledWith("mcp_management", { action: "commit", values: { draft_id: "draft-id", tool_names: ["lookup"] } });
    } finally {
      await act(async () => root.unmount());
      fixture.remove();
    }
  });

  it("lets an admin explicitly approve a change tool on a server with no read tools", async () => {
    const changeTools = [tools[1]];
    request.mockImplementation(async (_method, { action }) => {
      if (action === "list") return { servers: [] };
      if (action === "prepare") return { id: "draft-id", stage: "review", auth: "public", name: "Library", endpoint, tools: changeTools, enabled_tools: ["publish"] };
      if (action === "commit") return { id: "server-id", status: "connected", auth: "public", name: "Library", endpoint, tools: changeTools, enabled_tools: ["publish"], revision: 1 };
      throw new Error("Unexpected MCP action");
    });
    const fixture = document.body.appendChild(document.createElement("div"));
    const root = createRoot(fixture);
    const button = (label: string) => [...fixture.querySelectorAll("button")].find(item => item.textContent === label)!;
    try {
      await act(async () => root.render(<McpIntegrations active
        setupRequest={{ endpoint, requestId: "changes-only" }} renderOverview={start => start} />));
      await act(async () => button("Check endpoint").click());
      const choice = fixture.querySelector<HTMLInputElement>("input[type=checkbox]")!;
      expect(choice.checked).toBe(false);
      expect(choice.disabled).toBe(false);
      expect(fixture.textContent).toContain("may update data or control devices");
      expect(button("Add server").disabled).toBe(true);
      await act(async () => choice.click());
      expect(request).not.toHaveBeenCalledWith("mcp_management", expect.objectContaining({ action: "commit" }));
      await act(async () => button("Add server").click());
      expect(request).toHaveBeenCalledWith("mcp_management", { action: "commit", values: { draft_id: "draft-id", tool_names: ["publish"] } });
      expect(fixture.querySelector(".mcp-tool-row .mcp-tag")?.textContent).toBe("Can make changes");
      expect(fixture.querySelector(".mcp-tool-row .mcp-status")?.textContent).toBe("Enabled");
    } finally {
      await act(async () => root.unmount());
      fixture.remove();
    }
  });

  it("saves an empty selection to revoke access to the last approved tool", async () => {
    const server = { id: "server-id", status: "connected", auth: "public", name: "Library", endpoint, tools, enabled_tools: ["publish"], revision: 1 };
    request.mockImplementation(async (_method, { action }) => {
      if (action === "list") return { servers: [server] };
      if (action === "update_tools") return { ...server, enabled_tools: [], revision: 2 };
      throw new Error("Unexpected MCP action");
    });
    const fixture = document.body.appendChild(document.createElement("div"));
    const root = createRoot(fixture);
    const button = (label: string) => [...fixture.querySelectorAll("button")].find(item => item.textContent === label)!;
    try {
      await act(async () => root.render(<McpIntegrations active renderOverview={start => start} />));
      await act(async () => button("Manage").click());
      await act(async () => button("Edit tool access").click());
      const choices = [...fixture.querySelectorAll<HTMLInputElement>("input[type=checkbox]")];
      expect(choices.map(choice => choice.checked)).toEqual([false, true, false]);
      await act(async () => choices[1].click());
      expect(request).not.toHaveBeenCalledWith("mcp_management", expect.objectContaining({ action: "update_tools" }));
      expect(button("Save tool access").disabled).toBe(false);
      await act(async () => button("Save tool access").click());
      expect(request).toHaveBeenCalledWith("mcp_management", { action: "update_tools", values: { server_id: "server-id", revision: 1, tool_names: [] } });
      expect(fixture.querySelectorAll(".mcp-tool-row")[1].querySelector(".mcp-status")?.textContent).toBe("Disabled");
    } finally {
      await act(async () => root.unmount());
      fixture.remove();
    }
  });

  it("uses one approval for Desktop and the admin's linked Telegram chat", async () => {
    let server = { id: "server-id", status: "connected", auth: "public", name: "Library", endpoint, tools,
      enabled_tools: ["publish"], revision: 1, telegram_tool_names: ["publish"] };
    request.mockImplementation(async (_method, { action, values }) => {
      if (action === "list") return { servers: [server] };
      if (action === "update_tools") {
        expect(values.revision).toBe(server.revision);
        server = { ...server, enabled_tools: values.tool_names, revision: server.revision + 1 };
        return server;
      }
      throw new Error("Unexpected MCP action");
    });
    const fixture = document.body.appendChild(document.createElement("div"));
    const root = createRoot(fixture);
    const button = (label: string) => [...fixture.querySelectorAll("button")].find(item => item.textContent === label)!;
    const choices = () => [...fixture.querySelectorAll<HTMLInputElement>("input[type=checkbox]")];
    const toolActions = () => request.mock.calls.filter(([, { action }]) => action === "update_tools");
    try {
      await act(async () => root.render(<McpIntegrations active renderOverview={start => start} />));
      await act(async () => button("Manage").click());
      expect(fixture.textContent).toContain("Desktop and in their linked private Telegram chat");
      expect(button("Edit Telegram access")).toBeUndefined();
      expect(fixture.querySelectorAll(".mcp-tool-badges")[1].textContent).toBe("Can make changesEnabled");
      await act(async () => button("Edit tool access").click());
      expect(document.activeElement?.textContent).toBe("Edit tool access");
      expect(choices().map(choice => choice.checked)).toEqual([false, true, false]);
      expect(fixture.textContent).toContain("Changes apply to Desktop and the admin’s linked private Telegram chat.");
      await act(async () => choices()[0].click());
      expect(toolActions()).toHaveLength(0);
      await act(async () => button("Save tool access").click());
      expect(fixture.textContent).toContain("Tool access saved.");
      expect(fixture.querySelectorAll(".mcp-tool-badges")[0].textContent).toBe("Read-onlyEnabled");
      await act(async () => button("Edit tool access").click());
      expect(choices().map(choice => choice.checked)).toEqual([true, true, false]);
      await act(async () => choices()[1].click());
      await act(async () => button("Save tool access").click());
      expect(toolActions()).toEqual([
        ["mcp_management", { action: "update_tools", values: { server_id: "server-id", revision: 1, tool_names: ["publish", "lookup"] } }],
        ["mcp_management", { action: "update_tools", values: { server_id: "server-id", revision: 2, tool_names: ["lookup"] } }],
      ]);
      expect(fixture.querySelectorAll(".mcp-tool-badges")[1].textContent).toBe("Can make changesDisabled");
    } finally {
      await act(async () => root.unmount());
      fixture.remove();
    }
  });

  it("refreshes open connection details when the daemon marks the token as rejected", async () => {
    const initial = { id: "server-id", status: "connected", auth: "bearer", name: "Home Assistant", endpoint, tools, enabled_tools: ["lookup"], revision: 1 };
    let server = initial;
    request.mockImplementation(async (_method, { action }) => {
      if (action === "list") return { servers: [server] };
      throw new Error("Unexpected MCP action");
    });
    const fixture = document.body.appendChild(document.createElement("div"));
    const root = createRoot(fixture);
    const show = (active: boolean) => <McpIntegrations active={active} renderOverview={start => start} />;
    const button = (label: string) => [...fixture.querySelectorAll("button")].find(item => item.textContent === label);
    try {
      await act(async () => root.render(show(true)));
      await act(async () => button("Manage")!.click());
      expect(button("Replace bearer token")).toBeDefined();
      await act(async () => root.render(show(false)));
      server = { ...initial, status: "reconnect_required", revision: 2 };
      await act(async () => root.render(show(true)));
      expect(fixture.textContent).toContain("Reconnect required");
      expect(button("Reconnect")).toBeDefined();
      expect(button("Replace bearer token")).toBeUndefined();
      expect(button("Edit tool access")?.disabled).toBe(true);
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

  it("uses a write-only token for setup after browser sign-in proves unavailable", async () => {
    request.mockImplementation(async (_method, { action, values }) => {
      if (action === "list") return { servers: [] };
      if (action === "prepare") {
        if (!values.bearer_token) throw new Error("mcp_authorization_unsupported");
        if (values.bearer_token !== fixtureToken) throw new Error("McpError: mcp_bearer_rejected");
        return { id: "draft-id", stage: "review", auth: "bearer", name: "Library", endpoint, tools, enabled_tools: [] };
      }
      if (action === "commit") return { id: "server-id", status: "connected", auth: "bearer", name: "Library", endpoint, tools, enabled_tools: ["lookup"], revision: 1 };
      throw new Error("Unexpected MCP action");
    });
    const fixture = document.body.appendChild(document.createElement("div"));
    const root = createRoot(fixture);
    const button = (label: string) => [...fixture.querySelectorAll("button")].find(item => item.textContent === label)!;
    const token = () => fixture.querySelector<HTMLInputElement>("input[type=password]")!;
    const render = (active: boolean) => act(async () => root.render(<McpIntegrations active={active}
      setupRequest={{ endpoint, requestId: "token-setup" }} renderOverview={start => start} />));
    try {
      await render(true);
      expect(token().labels?.[0].textContent).toContain("Bearer token");
      await act(async () => button("Check endpoint").click());
      expect(fixture.querySelector("[role=alert]")?.textContent).toContain("enter it in the Bearer token field");

      token().value = "disposable-rejected-token";
      await act(async () => button("Retry connection").click());
      expect(fixture.querySelector("[role=alert]")?.textContent).toContain("The server rejected this bearer token");
      expect(token().value).toBe("");
      expect(token().getAttribute("aria-invalid")).toBe("true");
      expect(fixture.innerHTML).not.toContain("disposable-rejected-token");

      token().value = fixtureToken;
      await render(false);
      expect(token()).toBeNull();
      await render(true);
      expect(token().value).toBe("");

      token().value = ` ${fixtureToken} `;
      await act(async () => button("Retry connection").click());
      expect(request).toHaveBeenCalledWith("mcp_management", {
        action: "prepare", values: { endpoint, display_name: "", bearer_token: fixtureToken },
      });
      expect(document.activeElement?.textContent).toBe("Review tool access");
      expect(token()).toBeNull();
      expect(button("Add server").disabled).toBe(true);
      await act(async () => fixture.querySelector<HTMLInputElement>("input[type=checkbox]")!.click());
      await act(async () => button("Add server").click());
      expect(request).toHaveBeenLastCalledWith("mcp_management", { action: "commit", values: { draft_id: "draft-id", tool_names: ["lookup"] } });
      expect(fixture.textContent).toContain("Bearer token");
      expect(fixture.innerHTML).not.toContain(fixtureToken);
    } finally {
      await act(async () => root.unmount());
      fixture.remove();
    }
  });

  it("directs the admin to the full MCP path and withholds unrecognized daemon details", async () => {
    request.mockImplementation(async (_method, { action }) => {
      if (action === "list") return { servers: [] };
      if (action === "prepare") throw new Error("McpError: mcp_endpoint_not_found");
      throw new Error("Unexpected MCP action");
    });
    const fixture = document.body.appendChild(document.createElement("div"));
    const root = createRoot(fixture);
    const button = (label: string) => [...fixture.querySelectorAll("button")].find(item => item.textContent === label)!;
    try {
      await act(async () => root.render(<McpIntegrations active
        setupRequest={{ endpoint, requestId: "endpoint-not-found" }} renderOverview={start => start} />));
      await act(async () => button("Check endpoint").click());
      expect(fixture.querySelector("[role=alert]")?.textContent).toContain("full MCP URL, including its path");
      const endpointInput = fixture.querySelector<HTMLInputElement>("input[type=url]")!;
      expect(endpointInput.getAttribute("aria-invalid")).toBe("true");
      expect(fixture.querySelector("input[type=password]")?.hasAttribute("aria-invalid")).toBe(false);
      await vi.waitFor(() => expect(document.activeElement).toBe(endpointInput));

      request.mockRejectedValueOnce(new Error(`McpError: mcp_endpoint_not_found: ${fixtureToken}`));
      await act(async () => button("Retry connection").click());
      expect(fixture.querySelector("[role=alert]")?.textContent).toBe("Alphonse could not complete this request. Try again.");
      expect(fixture.textContent).not.toContain(fixtureToken);
    } finally {
      await act(async () => root.unmount());
      fixture.remove();
    }
  });

  it.each([
    ["oauth", "connected", "Set bearer token"],
    ["bearer", "reconnect_required", "Reconnect"],
  ])("lets an admin supply a new token for an existing %s connection", async (auth, status, actionLabel) => {
    const server = { id: "server-id", status, auth, name: "Library", endpoint, tools, enabled_tools: ["lookup", "publish"], revision: 1 };
    request.mockImplementation(async (_method, { action }) => {
      if (action === "list") return { servers: [server] };
      if (action === "prepare") return { id: "draft-id", stage: "review", auth: "bearer", name: "Library", endpoint, tools, enabled_tools: ["lookup", "publish"] };
      if (action === "cancel") return {};
      throw new Error("Unexpected MCP action");
    });
    const fixture = document.body.appendChild(document.createElement("div"));
    const root = createRoot(fixture);
    const button = (label: string) => [...fixture.querySelectorAll("button")].find(item => item.textContent === label)!;
    try {
      await act(async () => root.render(<McpIntegrations active renderOverview={start => start} />));
      await act(async () => button("Manage").click());
      await act(async () => button(actionLabel).click());
      const endpointInput = fixture.querySelector<HTMLInputElement>("input[type=url]")!;
      expect(endpointInput.value).toBe(endpoint);
      expect(endpointInput.disabled).toBe(true);
      const token = fixture.querySelector<HTMLInputElement>("input[type=password]")!;
      expect(document.activeElement).toBe(token);
      expect(token.required).toBe(true);
      expect(token.value).toBe("");
      await act(async () => button("Check endpoint").click());
      expect(request).not.toHaveBeenCalledWith("mcp_management", expect.objectContaining({ action: "prepare" }));
      token.value = fixtureToken;
      await act(async () => button("Retry connection").click());
      expect(request).toHaveBeenCalledWith("mcp_management", {
        action: "prepare", values: { endpoint, display_name: "Library", server_id: "server-id", bearer_token: fixtureToken },
      });
      expect([...fixture.querySelectorAll<HTMLInputElement>("input[type=checkbox]")].map(choice => choice.checked)).toEqual([true, true, false]);
      expect(request).not.toHaveBeenCalledWith("mcp_management", expect.objectContaining({ action: "commit" }));
      await act(async () => button("Cancel").click());
      expect(request).toHaveBeenCalledWith("mcp_management", { action: "cancel", values: { draft_id: "draft-id" } });
      expect(fixture.textContent).toContain(auth === "oauth" ? "Browser sign-in" : "Bearer token");
      expect(fixture.querySelector("input[type=password]")).toBeNull();
    } finally {
      await act(async () => root.unmount());
      fixture.remove();
    }
  });
});
