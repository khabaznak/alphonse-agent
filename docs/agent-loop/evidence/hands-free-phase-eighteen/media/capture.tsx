// @vitest-environment jsdom
// Copy into a disposable Desktop/src as capture.test.tsx. No live audio output.
import { readFileSync, writeFileSync } from "node:fs";
import { act } from "react";
import { createRoot } from "react-dom/client";
import { expect, it, vi } from "vitest";
import { ConversationMessage } from "./ConversationMessage";
import { ReadingOwner } from "./ReadAloud";

it("sends the matching local voice and the actual reply to Web Speech", async () => {
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  const root = createRoot(document.body.appendChild(document.createElement("div")));
  const read = (f: string) => JSON.parse(readFileSync(f, "utf-8"));
  const voices = read(process.env.INVENTORY!).map((v: { name: string }) =>
    ({ ...v, voiceURI: v.name, localService: true }));
  const speak = vi.fn();
  const packets = {};
  vi.stubGlobal("SpeechSynthesisUtterance", class { constructor(public text: string) {} });
  vi.stubGlobal("speechSynthesis", { getVoices: () => voices, speak, cancel: vi.fn() });
  try {
    for (const [id, source, reply_language, content] of read(process.env.PROMPTS!)) {
      if (source !== "desktop") continue;
      speak.mockClear();
      const message = { id: "owner:" + "3".repeat(32), content, role: "assistant" as const, reply_language };
      await act(async () => root.render(<ReadingOwner.Provider value="twin">
        <ConversationMessage message={message} timezone="America/Mexico_City" />
      </ReadingOwner.Provider>));
      expect(speak).not.toHaveBeenCalled();
      await act(async () => document.querySelector<HTMLButtonElement>(".read-aloud")!.click());
      expect(speak).toHaveBeenCalledTimes(1);
      const [{ text, lang, voice }] = speak.mock.calls[0];
      expect([text, lang, voice.localService]).toEqual([content, reply_language, true]);
      Object.assign(packets, { [id]: { text, lang, voice: voice.name } });
    }
    writeFileSync(process.env.PACKETS!, JSON.stringify(packets));
  } finally {
    await act(async () => root.unmount());
    vi.unstubAllGlobals();
  }
});
