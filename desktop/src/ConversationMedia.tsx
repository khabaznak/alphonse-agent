import { useCallback, useEffect, useRef, useState } from "react";
import { FileText, Mic, Paperclip, Square, Volume2, X } from "lucide-react";
import { languageNames, languages, stopReading, type VoiceLanguage } from "./ReadAloud";
import "./voiceSettings.css";
import { daemonRequest } from "./api";

export type Attachment = {
  name: string;
  mime_type: string;
  data_base64: string;
  kind: "voice" | "file";
};

const MAX_BYTES = 8 * 1024 * 1024;
const formats: Record<string, string> = {
  jpg: "image/jpeg", jpeg: "image/jpeg", png: "image/png", webp: "image/webp", gif: "image/gif",
  wav: "audio/wav", mp3: "audio/mpeg", ogg: "audio/ogg", webm: "audio/webm", m4a: "audio/mp4", mp4: "audio/mp4",
  pdf: "application/pdf", txt: "text/plain", csv: "text/csv", md: "text/markdown",
};

function encode(file: File, kind: Attachment["kind"]): Promise<Attachment> {
  const extension = file.name.split(".").pop()!.toLowerCase();
  const mime = Object.hasOwn(formats, extension) ? formats[extension] : "";
  if (!file.size || !mime || file.type.startsWith("video/")) {
    throw new Error("Choose a nonempty image, audio file, PDF, plain text, CSV or Markdown file.");
  }
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = reader.onabort = () => reject(new Error("Couldn’t read that file. Select it again."));
    reader.onload = () => resolve({
      name: file.name, mime_type: mime, kind, data_base64: String(reader.result).split(",")[1],
    });
    reader.readAsDataURL(file);
  });
}

function release(stream: MediaStream) {
  stream.getTracks().forEach(track => track.stop());
}

// Keep recordings and files in this owner's in-memory draft until confirmed ingress.
export function useConversationMedia(owner: string, active: boolean, available: boolean, sending: boolean) {
  const [attachments, setAttachments] = useState<Attachment[]>([]);
  const [stage, setStage] = useState<"idle" | "permission" | "recording" | "reading">("idle");
  const [error, setError] = useState("");
  const recorder = useRef<MediaRecorder | null>(null);
  const generation = useRef(0);
  const remaining = MAX_BYTES - attachments.reduce((sum, file) => {
    const encoded = file.data_base64;
    const padding = encoded.endsWith("==") ? 2 : encoded.endsWith("=") ? 1 : 0;
    return sum + encoded.length * 3 / 4 - padding;
  }, 0);
  const cancel = useCallback(() => {
    ++generation.current;
    const current = recorder.current;
    recorder.current = null;
    if (current) {
      current.onstop = current.ondataavailable = current.onerror = null;
      if (current.state === "recording") current.stop();
      release(current.stream);
    }
    setStage("idle");
  }, []);
  useEffect(() => {
    setAttachments([]);
    setError("");
    return cancel;
  }, [owner, cancel]);
  useEffect(() => {
    // A hidden window must never keep recording or silently lose a pending clip.
    const interrupt = () => {
      if (stage === "idle") return;
      cancel();
      setError("Adding media was interrupted. Check the draft before sending.");
    };
    if (!active) interrupt();
    const hide = () => { if (document.hidden) interrupt(); };
    document.addEventListener("visibilitychange", hide);
    return () => document.removeEventListener("visibilitychange", hide);
  }, [active, cancel, stage]);

  async function add(files: File[], kind: Attachment["kind"] = "file") {
    if (!files.length || (kind === "file" && stage !== "idle") || sending) return;
    if (!available) {
      setError("Use attachments in a new message after other work finishes.");
      return;
    }
    const token = ++generation.current;
    setStage("reading");
    setError("");
    try {
      if (files.length + attachments.length > 8) throw new Error("Attach up to eight files per message.");
      if (files.reduce((sum, file) => sum + file.size, 0) > remaining) {
        throw new Error("Keep attachments under 8 MB in total. Choose smaller files or record a shorter note.");
      }
      const encoded = await Promise.all(files.map(file => encode(file, kind)));
      if (token === generation.current) setAttachments(previous => [...previous, ...encoded]);
    } catch (cause) {
      if (token === generation.current) setError(cause instanceof Error ? cause.message : "Couldn’t attach that file.");
    } finally {
      if (token === generation.current) setStage("idle");
    }
  }

  async function record() {
    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === "undefined") {
      setError("Microphone recording is unavailable here. You can attach an audio file.");
      return;
    }
    stopReading();
    setStage("permission");
    setError("");
    const token = ++generation.current;
    let stream: MediaStream | undefined;
    try {
      const mimeType = ["audio/mp4", "audio/ogg;codecs=opus", "audio/webm;codecs=opus", "audio/webm"]
        .find(type => MediaRecorder.isTypeSupported(type));
      if (!mimeType) throw new Error("unsupported");
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      if (token !== generation.current) return release(stream);
      const instance = new MediaRecorder(stream, { mimeType });
      recorder.current = instance;
      const chunks: Blob[] = [];
      let bytes = 0;
      instance.ondataavailable = event => {
        bytes += event.data.size;
        if (bytes > remaining) {
          cancel();
          setError("This recording exceeds the 8 MB limit. Record a shorter note.");
        } else chunks.push(event.data);
      };
      instance.onerror = () => { cancel(); setError("Recording failed. Check your microphone and try again."); };
      instance.onstop = () => {
        release(instance.stream);
        recorder.current = null;
        if (!bytes) { setStage("idle"); setError("No sound was recorded. Please try again."); return; }
        const type = mimeType.split(";")[0];
        const extension = type === "audio/mp4" ? "m4a" : type.slice(6);
        void add([new File(chunks, "Voice note." + extension, { type })], "voice");
      };
      instance.start(1000);
      setStage("recording");
    } catch (cause) {
      if (stream) release(stream);
      if (token !== generation.current) return;
      cancel();
      setError(cause instanceof DOMException && cause.name === "NotAllowedError"
        ? "Microphone access was denied. Allow access in system settings or attach an audio file."
        : "Couldn’t start the microphone. Check it or attach an audio file.");
    }
  }

  const busy = stage !== "idle";
  const pending = Boolean(attachments.length || busy || error);
  return {
    attachments, error, stage, pending, available, sending, cancel, record, add,
    disabled: sending || busy || !available,
    blockSend: busy || Boolean(error) || Boolean(attachments.length && (!available || sending)),
    stop: () => {
      const instance = recorder.current;
      if (instance?.state !== "recording") return;
      setStage("reading");
      instance.stop();
      release(instance.stream);
    },
    dismiss: () => setError(""),
    remove: (file: Attachment) => setAttachments(current => current.filter(item => item !== file)),
    accepted: () => setAttachments(current => current === attachments ? [] : current),
  };
}

export type MediaDraft = ReturnType<typeof useConversationMedia>;

export function MediaButtons({ media }: { media: MediaDraft }) {
  const input = useRef<HTMLInputElement>(null);
  const recording = media.stage === "recording";
  return <>
    <input hidden type="file" multiple aria-label="Choose attachments" ref={input}
      accept={Object.keys(formats).map(key => "." + key).join(",")}
      onChange={event => {
        void media.add(Array.from(event.currentTarget.files ?? []));
        event.currentTarget.value = "";
      }} />
    <button className="composer-tool" type="button" disabled={media.disabled} onClick={() => input.current?.click()}
      title="Attach photos, audio or documents (8 MB total)" aria-label="Attach files"><Paperclip /></button>
    <button className="composer-tool" type="button" disabled={!recording && media.disabled}
      onClick={() => recording ? media.stop() : void media.record()} aria-label={recording ? "Stop recording" : "Record voice note"}
      title={recording ? "Stop recording" : "Record voice note"}>
      {recording ? <><Square fill="currentColor" /> Stop</> : <Mic />}
    </button>
  </>;
}

export function MediaPreview({ media }: { media: MediaDraft }) {
  if (!media.pending) return null;
  return <div className="media-preview">
    {media.attachments.length > 0 && <div className="composer-attachments" aria-label="Attachments">
      {media.attachments.map((item, index) => {
        const url = "data:" + item.mime_type + ";base64," + item.data_base64;
        return <div className="attachment-chip" key={index}>
          {item.mime_type.startsWith("image/") ? <img src={url} alt="" /> : <FileText />}
          <span title={item.name}>{item.name}</span>
          {item.mime_type.startsWith("audio/") && <audio controls preload="metadata" aria-label={"Preview " + item.name} src={url} />}
          <button type="button" disabled={media.sending || media.stage !== "idle"} aria-label={"Remove " + item.name} onClick={() => media.remove(item)}><X /></button>
        </div>;
      })}
    </div>}
    <div role="status">
      {media.stage === "recording" || media.stage === "permission"
        ? <><strong>{media.stage === "recording" ? "Recording…" : "Waiting for microphone access…"}</strong> <button type="button" onClick={media.cancel}>Cancel recording</button></>
        : media.stage === "reading" ? "Preparing attachments…"
        : media.attachments.length > 0 && (media.sending ? "Sending…" : media.available
          ? `Sending shares ${media.attachments.length} ${media.attachments.length === 1 ? "attachment" : "attachments"} with OpenAI for processing.`
          : "Use attachments in a new message. Remove them to send text separately.")}
    </div>
    {media.error && <div role="alert">{media.error} <button type="button" onClick={media.dismiss}>Dismiss</button></div>}
  </div>;
}

type Settings = {
  telegram_media: boolean;
  telegram_voice: boolean;
  voice_available: boolean;
  telegram_voices?: Record<VoiceLanguage, string>;
  available_voices?: {name: string; lang: string}[];
};

function TelegramVoiceChoices({ settings, disabled, onChange }: {
  settings: Settings; disabled: boolean; onChange: (voices: Record<VoiceLanguage, string>) => void;
}) {
  const [pending, setPending] = useState<VoiceLanguage>();
  const [error, setError] = useState(false);
  const [preview, setPreview] = useState<{ lang: VoiceLanguage; url: string }>();
  const generation = useRef(0);
  useEffect(() => () => { generation.current++; }, []);
  const choices = settings.telegram_voices;
  if (!choices || !settings.available_voices) return null;
  async function prepare(lang: VoiceLanguage, voice: string) {
    const id = ++generation.current;
    setPending(lang);
    setError(false);
    setPreview(undefined);
    try {
      const result = await daemonRequest<{mime_type: string; data_base64: string}>("preview_owner_voice", { lang, voice });
      if (result?.mime_type !== "audio/mp4" || !result.data_base64) throw new Error();
      if (id === generation.current) setPreview({ lang, url: "data:audio/mp4;base64," + result.data_base64 });
    } catch {
      if (id === generation.current) setError(true);
    } finally {
      if (id === generation.current) setPending(undefined);
    }
  }
  return <>
    <p className="voice-note">Telegram uses local voices on this Mac. If a matching voice is unavailable, Alphonse sends the full text.</p>
    {languages.map(lang => {
      const voices = settings.available_voices!.filter(v => v.lang.split("-")[0] === lang);
      const choice = choices[lang];
      return <div className="voice-choice" key={lang}>
        <label>{languageNames[lang]}
          <select disabled={disabled || !!pending || (!voices.length && !choice)} value={choice} onChange={e => {
            setPreview(undefined);
            setError(false);
            onChange({ ...choices, [lang]: e.target.value });
          }}>
            <option value="">{voices.length ? "Automatic" : "No local voice installed"}</option>
            {choice && !voices.some(v => v.name === choice) && <option disabled value={choice}>Unavailable · automatic fallback</option>}
            {voices.map(v => <option key={v.name} value={v.name}>{v.name} · {v.lang}</option>)}
          </select>
        </label>
        <button className="voice-preview" type="button" disabled={disabled || !!pending || !voices.length}
          aria-label={"Preview " + languageNames[lang] + " Telegram voice"} onClick={() => void prepare(lang, choice)}>
          <Volume2 size={15} />{pending === lang ? "Preparing…" : "Preview"}
        </button>
        {preview?.lang === lang && <audio controls preload="metadata" aria-label={languageNames[lang] + " Telegram sample"} src={preview.url} />}
      </div>;
    })}
    {error && <p role="alert">Couldn’t prepare the sample. Check installed voices or select Automatic.</p>}
  </>;
}

export function MediaToolsSettingsSection() {
  const [settings, setSettings] = useState<Settings>();
  const [notice, setNotice] = useState("Loading media settings…");
  const [saving, setSaving] = useState(false);
  useEffect(() => {
    void daemonRequest<Settings>("owner_media_settings").then(saved => {
      if (typeof saved?.telegram_media !== "boolean" || typeof saved.telegram_voice !== "boolean" || typeof saved.voice_available !== "boolean") throw new Error();
      setSettings(saved);
      setNotice("");
    }).catch(() => setNotice("Media settings are unavailable. Reconnect to Alphonse and reopen Settings."));
  }, []);
  async function save() {
    if (!settings) return;
    setSaving(true);
    setNotice("Saving…");
    try {
      const saved = await daemonRequest<Settings>("save_owner_media_settings", {
        telegram_media: settings.telegram_media, telegram_voice: settings.telegram_voice,
        ...(settings.telegram_voices && { telegram_voices: settings.telegram_voices }),
      });
      if (saved?.telegram_media !== settings.telegram_media || saved.telegram_voice !== settings.telegram_voice
          || (settings.telegram_voices && languages.some(lang => saved.telegram_voices?.[lang] !== settings.telegram_voices?.[lang]))) throw new Error();
      setSettings(saved);
      setNotice("Media settings saved.");
    } catch {
      setNotice("Couldn’t confirm these settings. Check them before sending private media.");
    } finally { setSaving(false); }
  }
  return <section className="setting-group telegram-media">
    <div className="setting-group-heading"><h3>Telegram media</h3>
      <p>In your private chat, Alphonse can share voice notes, photos and files with OpenAI to understand them.</p></div>
    {settings && <>
      <label className="setting-row"><input type="checkbox" checked={settings.telegram_media} disabled={saving}
        onChange={e => { setSettings({ ...settings, telegram_media: e.target.checked }); setNotice("Unsaved changes"); }} /> Allow cloud processing of Telegram attachments</label>
      <label className="setting-row"><input type="checkbox" checked={settings.telegram_voice} disabled={saving || (!settings.voice_available && !settings.telegram_voice)}
        onChange={e => { setSettings({ ...settings, telegram_voice: e.target.checked }); setNotice("Unsaved changes"); }} /> Send voice replies on Telegram</label>
      {settings.voice_available && settings.telegram_voice && <TelegramVoiceChoices settings={settings} disabled={saving}
        onChange={telegram_voices => { setSettings({ ...settings, telegram_voices }); setNotice("Unsaved changes"); }} />}
      {!settings.voice_available && <p>Voice replies are unavailable on this device. Alphonse can still reply in text.</p>}
    </>}
    <div className="settings-save-actions">{settings && <button type="button" disabled={saving} onClick={() => void save()}>Save media settings</button>}
      <p role="status">{notice}</p></div>
  </section>;
}
