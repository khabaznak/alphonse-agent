// @vitest-environment jsdom
import { act } from "react";
import { createRoot } from "react-dom/client";
import { describe, expect, it, vi } from "vitest";
import { ConversationMessage } from "./ConversationMessage";
import { decodePrivateProviderSurface, type A2uiComponent } from "./a2ui";

function reviewComponents(number: number): A2uiComponent[] {
  const source = `source_${number}`;
  return [
    { id: "root", component: "Card", children: ["title", "findings", "citation", "sources"] },
    { id: "title", component: "Text", variant: "heading", text: "Deadlines & next steps" },
    { id: "findings", component: "Markdown", text:
      `## What changed\n\n- **New date** [${number}](#source-${number}) [${number}] \`[${number}]\` [10]\n- [External](https://example.invalid) [9](#source-9)\n\n![Image](https://example.invalid/pixel)\n<script>no</script>` },
    { id: "citation", component: "EmailCitation", sourceNumber: number },
    { id: "sources", component: "Disclosure", label: "Cited emails", children: ["source_list"] },
    { id: "source_list", component: "List", children: [source] },
    { id: source, component: "Column", children: [`${source}_title`, `${source}_excerpt`] },
    { id: `${source}_title`, component: "Text", variant: "strong", text: "Packing [updated] <latest>" },
    { id: `${source}_excerpt`, component: "Text", variant: "quote", text: "**literal** <img src=https://example.invalid>" },
  ];
}

function stream(items: A2uiComponent[], messageId = "mail") {
  const surfaceId = `private-gmail:${messageId}`;
  return [
    { version: "v0.9.1", createSurface: { surfaceId, catalogId: "alphonse.desktop.catalog.v2", sendDataModel: false } },
    { version: "v0.9.1", updateComponents: { surfaceId, components: items } },
  ];
}

describe("private Gmail Evidence review", () => {
  it("does not admit a citation to another source even if the source number is syntactically valid", () => {
    const invalid = reviewComponents(28).map((item) => item.id === "citation" ? { ...item, sourceNumber: 29 } : item);
    expect(decodePrivateProviderSurface(stream(invalid), "mail", "gmail")).toBeUndefined();
  });

  it("renders a dense 300-source card and focuses its last source", async () => {
    expect(decodePrivateProviderSurface(stream(reviewComponents(301)), "mail", "gmail")).toBeUndefined();
    const full = reviewComponents(300);
    const sourceList = full.find(item => item.id === "source_list")!;
    sourceList.children = [];
    for (let number = 1; number < 300; number++) {
      const source = `source_${number}`;
      sourceList.children!.push(source);
      full.push(
        { id: source, component: "Column", children: [`${source}_title`, `${source}_meta`, `${source}_excerpt`] },
        { id: `${source}_title`, component: "Text", variant: "strong", text: "Synthetic subject" },
        { id: `${source}_meta`, component: "Text", text: "Gmail preview" },
        { id: `${source}_excerpt`, component: "Text", variant: "quote", text: "Synthetic quote" },
      );
    }
    sourceList.children.push("source_300");
    expect(full.length).toBeGreaterThan(560);
    const surface = decodePrivateProviderSurface(stream(full), "mail", "gmail");
    expect(surface?.components.source_list.children).toHaveLength(300);
    vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
    const host = document.body.appendChild(document.createElement("div"));
    const react = createRoot(host);
    try {
      await act(async () => react.render(<ConversationMessage timezone="America/Mexico_City" message={{
        id: "mail", role: "assistant", content: "fallback", private_reply_owner: "owner", private_reply_surface: surface,
      }} />));
      const rows = host.querySelectorAll("[data-email-source]");
      expect(rows).toHaveLength(300);
      const button = host.querySelector<HTMLButtonElement>('button[aria-label="Read email source 300"]')!;
      await act(async () => button.click());
      expect(document.activeElement).toBe(rows[299]);
      expect(rows[299].getAttribute("data-email-source")).toBe("300");
    } finally {
      await act(async () => react.unmount());
      host.remove();
      vi.unstubAllGlobals();
    }
  });

  it.each([8, 28, 100, 300])("formats synthesis and focuses the literal excerpt for source %i from each citation form", async number => {
    vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
    const host = document.body.appendChild(document.createElement("div"));
    const react = createRoot(host);
    try {
      const surface = decodePrivateProviderSurface(stream(reviewComponents(number)), "mail", "gmail");
      expect(surface).toBeDefined();
      await act(async () => react.render(<ConversationMessage timezone="America/Mexico_City" message={{
        id: "mail", role: "assistant", content: "fallback", private_reply_owner: "owner", private_reply_surface: surface,
      }} />));
      expect(host.querySelector("h4")?.textContent).toBe("What changed");
      expect(host.querySelector(".provider-markdown ul li strong")?.textContent).toBe("New date");
      expect(host.querySelectorAll("a, img, script")).toHaveLength(0);
      const citations = [...host.querySelectorAll<HTMLButtonElement>(`button[aria-label="Read email source ${number}"]`)];
      expect(citations).toHaveLength(3);
      expect(host.querySelector(".provider-evidence-pane ol q")).not.toBeNull();
      expect(host.querySelector("code")?.textContent).toBe(`[${number}]`);
      expect(host.querySelector(".provider-markdown")?.textContent).toContain("[10]");
      for (const button of citations) {
        await act(async () => button.click());
        const source = host.querySelector(`[data-email-source="${number}"]`)!;
        expect(source.getAttribute("data-selected-source")).toBe("true");
        expect(document.activeElement).toBe(source);
        expect(source.querySelector("q")?.textContent).toBe("**literal** <img src=https://example.invalid>");
        expect(source.querySelector("q strong")).toBeNull();
      }
    } finally {
      await act(async () => react.unmount());
      host.remove();
      vi.unstubAllGlobals();
    }
  });
});
