import { createContext, type RefObject, useContext, useEffect, useRef, useState } from "react";
import { Square, Volume2 } from "lucide-react";

export const ReadingOwner = createContext("");
export const languages = ["es", "en"] as const;
export type VoiceLanguage = typeof languages[number];
export const languageNames = { es: "Spanish", en: "English" };
const samples = {
  es: "Revisa el horno a las siete y cuarto. Debe marcar ciento ochenta grados.",
  en: "Check the oven at seven fifteen. It should read one hundred and eighty degrees.",
};
const key = (owner: string, lang = "") => "alphonse.desktop.localVoice." + owner + (lang ? "." + lang : "");
function preferredVoice(owner: string, lang = "") {
  try { return localStorage.getItem(key(owner, lang)) || ""; }
  catch { return ""; }
}
function localVoices() {
  return window.speechSynthesis?.getVoices().filter(voice => voice.localService) ?? [];
}

function resolveVoice(owner: string, language?: string) {
  const tag = language?.toLowerCase().replace("_", "-");
  const family = tag?.split("-")[0];
  const voices = localVoices().filter(v => !family || v.lang.toLowerCase().split(/[-_]/)[0] === family);
  const byId = (uri: string) => voices.find(v => v.voiceURI === uri);
  const regional = family === "es" ? "es-mx" : family === "en" ? "en-us" : navigator.language.toLowerCase();
  const sameRegion = (v: SpeechSynthesisVoice) => v.lang.toLowerCase().replace("_", "-") === (tag?.includes("-") ? tag : regional);
  return byId(preferredVoice(owner, family)) ?? byId(preferredVoice(owner))
    ?? voices.find(v => sameRegion(v) && /^(Paulina|Samantha)\b/.test(v.name))
    ?? voices.find(sameRegion) ?? voices.find(v => v.default) ?? voices[0];
}

export function VoicePreference({ owner }: { owner: string }) {
  const [voices, setVoices] = useState(localVoices);
  const [saveError, setSaveError] = useState(false);
  useEffect(() => {
    const refresh = () => setVoices(localVoices());
    window.speechSynthesis?.addEventListener?.("voiceschanged", refresh);
    return () => window.speechSynthesis?.removeEventListener?.("voiceschanged", refresh);
  }, []);
  function save(lang: string, voice: string) {
    try {
      stopReading();
      localStorage.setItem(key(owner, lang), voice);
      setVoices(localVoices());
      setSaveError(false);
    } catch { setSaveError(true); }
  }
  return <section className="setting-group">
    <div className="setting-group-heading"><h3>Read aloud on this device</h3>
      <p>{voices.length ? "Alphonse matches the reply language with a voice installed on this device. Changes save automatically."
        : "No installed speech voices are available."}</p>
    </div>
    {voices.length > 0 && <>
      <label>Default reading voice
        <select value={preferredVoice(owner)} onChange={e => save("", e.target.value)}>
          <option value="">Device default</option>
          {voices.map((voice, i) => <option key={i} value={voice.voiceURI}>{voice.name} · {voice.lang}</option>)}
        </select>
      </label>
      {languages.map(lang => {
        const options = voices.filter(v => v.lang.toLowerCase().split(/[-_]/)[0] === lang);
        const choice = preferredVoice(owner, lang);
        return <div className="voice-choice" key={lang}>
          <label>{languageNames[lang]}
            <select disabled={!options.length} value={choice} onChange={e => save(lang, e.target.value)}>
              <option value="">{options.length ? "Automatic" : "No local voice installed"}</option>
              {choice && !options.some(v => v.voiceURI === choice) && <option value={choice} disabled>Unavailable · automatic fallback</option>}
              {options.map((voice, i) => <option key={i} value={voice.voiceURI}>{voice.name} · {voice.lang}</option>)}
            </select>
          </label>
          {options.length > 0 && <ReadAloud previewOwner={owner} language={lang} text={samples[lang]} />}
        </div>;
      })}
    </>}
    {saveError && <p role="alert">Couldn’t save the reading voice on this device.</p>}
  </section>;
}

let current: { utterance: SpeechSynthesisUtterance; reset: () => void } | undefined;
export function stopReading() {
  if (!current) return;
  current.reset();
  current = undefined;
  window.speechSynthesis.cancel();
}

export function ReadAloud({ text, rendered, language, previewOwner }: {
  text: string; rendered?: RefObject<HTMLDivElement | null>; language?: string; previewOwner?: string;
}) {
  const currentOwner = useContext(ReadingOwner);
  const owner = previewOwner ?? currentOwner;
  const preview = previewOwner !== undefined;
  const [reading, setReading] = useState(false);
  const [error, setError] = useState("");
  const mine = useRef<SpeechSynthesisUtterance | null>(null);
  useEffect(() => () => {
    if (current?.utterance === mine.current) stopReading();
  }, [text, owner, language]);

  function toggle() {
    stopReading();
    if (reading) return;
    const unavailable = "Can’t read aloud here. Check your device’s speech settings.";
    try {
      const voice = resolveVoice(owner, language);
      if (!voice) { setError(unavailable); return; }
      const utterance = new SpeechSynthesisUtterance(rendered?.current?.innerText || text);
      utterance.voice = voice;
      utterance.lang = voice.lang;
      mine.current = utterance;
      current = { utterance, reset: () => setReading(false) };
      const finish = (failed: boolean) => {
        if (current?.utterance !== utterance) return;
        current = undefined;
        setReading(false);
        if (failed) setError(unavailable);
      };
      utterance.onend = () => finish(false);
      utterance.onerror = () => finish(true);
      setReading(true);
      setError("");
      window.speechSynthesis.speak(utterance);
    } catch {
      current = undefined;
      setReading(false);
      setError(unavailable);
    }
  }
  return <>
    <button type="button" className={preview ? "voice-preview" : "read-aloud"} onClick={toggle}
      aria-label={preview ? (reading ? "Stop preview" : "Preview " + languageNames[language as VoiceLanguage] + " reading voice") : undefined}>
      {reading ? <><Square size={13} fill="currentColor" />{preview ? "Stop" : "Stop reading"}</> : <><Volume2 size={15} />{preview ? "Preview" : "Read aloud"}</>}
    </button>
    {error && <small role="status">{error}</small>}
  </>;
}
