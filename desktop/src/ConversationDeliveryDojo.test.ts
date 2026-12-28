// @vitest-environment jsdom
import { act, createElement, useState } from "react";
import { createRoot } from "react-dom/client";
import { expect, it, onTestFinished, vi } from "vitest";
import * as api from "./api";
import { OwnerConversation } from "./ownerConversation";
import { useOwnerComposerDrafts } from "./useOwnerComposerDrafts";
import type { OwnerSavedDraft } from "./OwnerSavedDrafts";

const active = "a".repeat(32);
const text = "  Include the pears too.  ";

// S4. The watch and command run on separate sockets. Either can win the
// race after the service accepts an add but its command response is lost.
it.each([
  ["watch first", ""], ["disconnect first", ""],
  ["watch first", "A different request"], ["disconnect first", "A different request"],
])("reconciles one accepted follow-up with no replay (%s, edit %s)", async (order, edit) => {
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  const root = createRoot(document.createElement("div"));
  onTestFinished(async () => {
    await act(async () => root.unmount());
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });
  let disconnect!: () => void;
  const add = new Promise<never>((_, reject) => { disconnect = () => reject(new Error("Socket closed")); });
  const calls = vi.spyOn(api, "daemonRequest").mockImplementation(async (method, params) => {
    if (method === "experimental_owner_composer_save") return { id: params?.id, status: "saved" };
    if (method === "experimental_owner_followup_add") return add;
    throw new Error("Unexpected command " + method);
  });
  const conversation = new OwnerConversation(api.daemonRequest);
  let composer!: ReturnType<typeof useOwnerComposerDrafts>;
  let prompt!: string;
  let type!: (text: string) => void;
  function Composer({ drafts }: { drafts: OwnerSavedDraft[] }) {
    const [value, setPrompt] = useState(text);
    prompt = value;
    type = setPrompt;
    composer = useOwnerComposerDrafts(conversation, setPrompt, { legacy: false, data: { drafts } });
    return null;
  }
  const render = (drafts: OwnerSavedDraft[]) => act(async () => root.render(createElement(Composer, { drafts })));
  await render([]);
  expect(composer.canSend(text.trim(), text)).toBe(true);
  let sending!: Promise<void>;
  await act(async () => { sending = composer.submit("queue", text, active); });
  const id = calls.mock.calls[0][1]?.id as string;
  const receipt = { id, active_message_id: active, prompt: text.trim(), resolution: "submitted" } as const;
  expect(id).toMatch(/^[a-f0-9]{32}$/);
  expect(calls.mock.calls[1]).toEqual(["experimental_owner_followup_add", {
    active_message_id: active, prompt: receipt.prompt, request_id: id,
  }]);
  await render([{ ...receipt, resolution: "unresolved" }]);
  if (edit) await act(async () => type(edit));
  if (order === "watch first") await render([receipt]);
  await act(async () => { disconnect(); await sending; });
  if (order === "disconnect first") {
    expect(prompt).toBe(edit || text);
    expect(composer.notice).toBeTruthy();
    await render([receipt]);
  }
  expect(composer.drafts).toEqual([receipt]);
  expect(composer.notice).toBeUndefined();
  expect(prompt).toBe(edit);
  expect(calls).toHaveBeenCalledTimes(2);
});
