// @vitest-environment jsdom
import { act } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, expect, it, vi } from "vitest";
import { ConversationMessage } from "./ConversationMessage";
import { MediaButtons, MediaPreview, MediaToolsSettingsSection, useConversationMedia } from "./ConversationMedia";
import { ReadingOwner, VoicePreference } from "./ReadAloud";
import { daemonRequest } from "./api";

vi.mock("./api", () => ({ daemonRequest: vi.fn() }));
(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const mount = () => {
  const element = document.body.appendChild(document.createElement("div"));
  const root = createRoot(element);
  return { element, root, close: async () => { await act(async () => root.unmount()); element.remove(); } };
};
afterEach(() => { vi.unstubAllGlobals(); vi.clearAllMocks(); });

it("plays only an ordinary answer using the chosen installed voice and supports cancellation", async () => {
  const { root, element, close } = mount();
  const voices = [
    { name: "Cloud", voiceURI: "remote", lang: "en-US", localService: false, default: true },
    { name: "Device", voiceURI: "device", lang: "en-US", localService: true },
    { name: "Local", voiceURI: "local", lang: "es-MX", localService: true },
  ];
  const synth = { getVoices: () => voices, cancel: vi.fn(), speak: vi.fn() };
  vi.stubGlobal("speechSynthesis", synth);
  vi.stubGlobal("SpeechSynthesisUtterance", class { constructor(public text: string) {} });
  const storage = new Map();
  vi.stubGlobal("localStorage", { getItem: (key: string) => storage.get(key), setItem: (key: string, value: string) => storage.set(key, value) });
  const message = { id: "owner:" + "1".repeat(32), content: "Llega a las cinco.", role: "assistant" as const };
  try {
    await act(async () => root.render(<ReadingOwner.Provider value="test-owner">
      <VoicePreference owner="test-owner" />
      <ConversationMessage message={{ ...message, role: "user" }} timezone="UTC" />
      <ConversationMessage message={{ ...message, private_reply_owner: "test-owner" }} timezone="UTC" />
      <ConversationMessage message={message} timezone="UTC" />
    </ReadingOwner.Provider>));
    expect(element.querySelectorAll(".read-aloud")).toHaveLength(1);
    expect(element.textContent).not.toContain("Cloud");
    const select = element.querySelector("select")!;
    await act(async () => { select.value = "local"; select.dispatchEvent(new Event("change", { bubbles: true })); });
    const button = element.querySelector<HTMLButtonElement>(".read-aloud")!;
    expect(synth.speak).not.toHaveBeenCalled();
    await act(async () => button.click());
    expect(synth.speak).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({ text: message.content, voice: voices[2] }));
    expect(button.textContent).toBe("Stop reading");
    await act(async () => button.click());
    expect(synth.cancel).toHaveBeenCalledOnce();
    expect(button.textContent).toBe("Read aloud");
    voices.splice(1);
    await act(async () => button.click());
    expect(element.textContent).toContain("Can’t read aloud");
    expect(synth.speak).toHaveBeenCalledOnce();
  } finally { await close(); }
});

function Draft({ active }: { active: boolean }) {
  const draft = useConversationMedia("owner", active, true, false);
  return <><MediaButtons media={draft} /><MediaPreview media={draft} /></>;
}

it("releases a late microphone stream when the owner leaves the conversation", async () => {
  const { root, element, close } = mount();
  const stop = vi.fn();
  let allow!: () => void;
  const pending = new Promise(resolve => { allow = () => resolve({ getTracks: () => [{ stop }] }); });
  vi.stubGlobal("navigator", { mediaDevices: { getUserMedia: async () => pending } });
  vi.stubGlobal("MediaRecorder", class { static isTypeSupported() { return true; } });
  try {
    await act(async () => root.render(<Draft active />));
    await act(async () => element.querySelector<HTMLButtonElement>('[aria-label="Record voice note"]')!.click());
    expect(element.textContent).toContain("Waiting for microphone");
    await act(async () => root.render(<Draft active={false} />));
    await act(async () => allow());
    expect(stop).toHaveBeenCalledOnce();
    expect(element.textContent).toContain("interrupted");
    expect(element.querySelector("audio")).toBeNull();
  } finally { await close(); }
});

it("shows permission denial and clears the notice without recording", async () => {
  const { root, element, close } = mount();
  vi.stubGlobal("navigator", { mediaDevices: { getUserMedia: async () => { throw new DOMException("denied", "NotAllowedError"); } } });
  vi.stubGlobal("MediaRecorder", class { static isTypeSupported() { return true; } });
  try {
    await act(async () => root.render(<Draft active />));
    await act(async () => element.querySelector<HTMLButtonElement>('[aria-label="Record voice note"]')!.click());
    expect(element.textContent).toContain("Microphone access was denied");
    await act(async () => element.querySelector<HTMLButtonElement>('[role="alert"] button')!.click());
    expect(element.querySelector(".media-preview")).toBeNull();
  } finally { await close(); }
});

it("saves both Telegram choices without passing identities or device capabilities", async () => {
  const { element, root, close } = mount();
  vi.mocked(daemonRequest).mockResolvedValueOnce({ telegram_media: false, telegram_voice: false, voice_available: true })
    .mockResolvedValueOnce({ telegram_media: true, telegram_voice: true, voice_available: true });
  try {
    await act(async () => root.render(<MediaToolsSettingsSection />));
    for (const input of element.querySelectorAll("input")) await act(async () => input.click());
    await act(async () => element.querySelector("button")!.click());
    expect(daemonRequest).toHaveBeenLastCalledWith("save_owner_media_settings", { telegram_media: true, telegram_voice: true });
    expect(element.textContent).toContain("Media settings saved.");
  } finally { await close(); }
});

it("selects local voices by reply language, keeps choices per owner and previews only on request", async () => {
  const { root, element, close } = mount();
  const voices = [
    { name: "Samantha", voiceURI: "en", lang: "en-US", localService: true, default: true },
    { name: "Paulina", voiceURI: "mx", lang: "es-MX", localService: true },
    { name: "Mónica", voiceURI: "es", lang: "es-ES", localService: true },
    { name: "Remote", voiceURI: "remote", lang: "es-MX", localService: false },
  ];
  const synth = { getVoices: () => voices, cancel: vi.fn(), speak: vi.fn() };
  vi.stubGlobal("speechSynthesis", synth);
  vi.stubGlobal("SpeechSynthesisUtterance", class { constructor(public text: string) {} });
  const storage = new Map();
  vi.stubGlobal("localStorage", { getItem: (key: string) => storage.get(key), setItem: (key: string, value: string) => storage.set(key, value) });
  async function show(owner: string, reply_language: string) {
    await act(async () => root.render(<ReadingOwner.Provider value={owner}>
      <VoicePreference owner={owner} />
      <ConversationMessage message={{ id: "owner:" + "2".repeat(32), role: "assistant", content: "Weber 150 °C", reply_language }} timezone="UTC" />
    </ReadingOwner.Provider>));
  }
  try {
    await show("one", "es-mx");
    expect(synth.speak).not.toHaveBeenCalled();
    expect(element.textContent).not.toContain("Remote");
    const read = () => act(async () => element.querySelector<HTMLButtonElement>(".read-aloud")!.click());
    await read();
    expect(synth.speak).toHaveBeenLastCalledWith(expect.objectContaining({ voice: voices[1] }));
    const select = element.querySelectorAll("select")[1];
    await act(async () => { select.value = "es"; select.dispatchEvent(new Event("change", { bubbles: true })); });
    await act(async () => element.querySelector<HTMLButtonElement>('[aria-label="Preview Spanish reading voice"]')!.click());
    expect(synth.speak).toHaveBeenLastCalledWith(expect.objectContaining({ text: expect.stringContaining("horno"), voice: voices[2] }));
    await show("one", "en-US");
    await read();
    expect(synth.speak).toHaveBeenLastCalledWith(expect.objectContaining({ voice: voices[0] }));
    await show("two", "es-MX");
    await read();
    expect(synth.speak).toHaveBeenLastCalledWith(expect.objectContaining({ voice: voices[1] }));
    await show("two", "fr");
    await read();
    expect(element.textContent).toContain("Can’t read aloud");
    expect(synth.speak).toHaveBeenCalledTimes(4);
  } finally { await close(); }
});

it("previews a synthetic Telegram sample and saves only language-specific choices", async () => {
  const { root, element, close } = mount();
  const settings = {telegram_media: false, telegram_voice: true, voice_available: true,
    available_voices: [{name: "Paulina", lang: "es-MX"}, {name: "Samantha", lang: "en-US"}],
    telegram_voices: {es: "", en: ""}};
  const chosen = {es: "Paulina", en: ""};
  vi.mocked(daemonRequest).mockResolvedValueOnce(settings)
    .mockResolvedValueOnce({mime_type: "audio/mp4", data_base64: "YWFj"})
    .mockResolvedValueOnce({...settings, telegram_voices: chosen});
  try {
    await act(async () => root.render(<MediaToolsSettingsSection />));
    const spanish = element.querySelector("select")!;
    expect(spanish.textContent).not.toContain("Samantha");
    await act(async () => { spanish.value = "Paulina"; spanish.dispatchEvent(new Event("change", { bubbles: true })); });
    await act(async () => element.querySelector<HTMLButtonElement>('[aria-label="Preview Spanish Telegram voice"]')!.click());
    expect(daemonRequest).toHaveBeenLastCalledWith("preview_owner_voice", {lang: "es", voice: "Paulina"});
    const audio = element.querySelector("audio")!;
    expect(audio.getAttribute("src")).toBe("data:audio/mp4;base64,YWFj");
    expect(audio.autoplay).toBe(false);
    await act(async () => element.querySelector<HTMLButtonElement>(".settings-save-actions button")!.click());
    expect(daemonRequest).toHaveBeenLastCalledWith("save_owner_media_settings", {
      telegram_media: false, telegram_voice: true, telegram_voices: chosen,
    });
    expect(element.textContent).toContain("Media settings saved.");
  } finally { await close(); }
});
