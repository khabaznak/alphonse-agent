import { createContext, type RefObject, useContext, useEffect, useRef, useState } from "react";
import { Square, Volume2 } from "lucide-react";

export const ReadingOwner = createContext("");
const key = (owner: string) => "alphonse.desktop.localVoice." + owner;
function preferredVoice(owner: string) {
  try { return localStorage.getItem(key(owner)) || ""; }
  catch { return ""; }
}
function localVoices() {
  return window.speechSynthesis?.getVoices().filter(voice => voice.localService) ?? [];
}

export function VoicePreference({ owner }: { owner: string }) {
  const [voices, setVoices] = useState(localVoices);
  const [choice, setChoice] = useState(() => preferredVoice(owner));
  const [saveError, setSaveError] = useState(false);
  useEffect(() => {
    const refresh = () => setVoices(localVoices());
    window.speechSynthesis?.addEventListener?.("voiceschanged", refresh);
    return () => window.speechSynthesis?.removeEventListener?.("voiceschanged", refresh);
  }, []);
  return <section className="setting-group">
    <div className="setting-group-heading"><h3>Read aloud on this device</h3>
      <p>{voices.length ? "Choose an installed voice. Use Read aloud below an answer to listen." : "No installed speech voices are available."}</p>
    </div>
    {voices.length > 0 && <label>Reading voice
      <select value={choice} onChange={e => {
        try {
          localStorage.setItem(key(owner), e.target.value);
          setChoice(e.target.value);
          setSaveError(false);
        } catch { setSaveError(true); }
      }}>
        <option value="">Device default</option>
        {voices.map((voice, i) => <option key={i} value={voice.voiceURI}>{voice.name} · {voice.lang}</option>)}
      </select>
    </label>}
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

export function ReadAloud({ text, rendered }: { text: string; rendered: RefObject<HTMLDivElement | null> }) {
  const owner = useContext(ReadingOwner);
  const [reading, setReading] = useState(false);
  const [error, setError] = useState("");
  const mine = useRef<SpeechSynthesisUtterance | null>(null);
  useEffect(() => () => {
    if (current?.utterance === mine.current) stopReading();
  }, [text]);

  function toggle() {
    stopReading();
    if (reading) return;
    const unavailable = "Can’t read aloud here. Check your device’s speech settings.";
    try {
      const voices = localVoices();
      const preferred = preferredVoice(owner);
      const voice = voices.find(v => v.voiceURI === preferred) ?? voices.find(v => v.default) ?? voices.find(v => v.lang === navigator.language) ?? voices[0];
      if (!voice) { setError(unavailable); return; }
      const utterance = new SpeechSynthesisUtterance(rendered.current?.innerText || text);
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
    <button type="button" className="read-aloud" onClick={toggle}>
      {reading ? <><Square size={13} fill="currentColor" />Stop reading</> : <><Volume2 size={15} />Read aloud</>}
    </button>
    {error && <small role="status">{error}</small>}
  </>;
}
