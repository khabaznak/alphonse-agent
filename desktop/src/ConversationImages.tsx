import { useContext, useEffect, useRef, useState } from "react";
import { ImageOff, Maximize2, X } from "lucide-react";
import { daemonRequest } from "./api";
import { ReadingOwner } from "./ReadAloud";
import type { ChatMessage, ConversationImage } from "./types";
import "./conversationImages.css";

type ImageHistory = NonNullable<ChatMessage["imageHistory"]>;
type ImageData = { mime_type: string; data_base64: string };

async function readImage(owner: string, event: string, file: ConversationImage) {
  const data = await daemonRequest<ImageData>("owner_conversation_image", {
    user: owner, event_id: event, position: file.position,
  });
  if (data.mime_type !== file.mime_type || typeof data.data_base64 !== "string" || !data.data_base64) {
    throw new Error("Image unavailable");
  }
  return `data:${file.mime_type};base64,${data.data_base64}`;
}

function ImageCard({ owner, event, file }: { owner: string; event: string; file: ConversationImage }) {
  const frame = useRef<HTMLDivElement>(null);
  const dialog = useRef<HTMLDialogElement>(null);
  const [visible, setVisible] = useState(false);
  const [preview, setPreview] = useState<string>();
  const [failed, setFailed] = useState(false);
  const [expanded, setExpanded] = useState<string>();
  const [opening, setOpening] = useState(false);
  const generation = useRef(0);

  // Image bytes never enter the history model, local storage or a remote URL.
  useEffect(() => {
    if (!file.available || !frame.current) return;
    if (typeof IntersectionObserver === "undefined") {
      setVisible(true);
      return;
    }
    const observer = new IntersectionObserver(([entry]) => setVisible(entry.isIntersecting));
    observer.observe(frame.current);
    return () => observer.disconnect();
  }, [file.available]);

  useEffect(() => {
    ++generation.current;
    if (!visible || !file.available) return;
    const clear = () => {
      ++generation.current;
      dialog.current?.close();
      setExpanded(undefined);
      setOpening(false);
      setPreview(undefined);
    };
    const load = () => {
      clear();
      if (document.hidden) return;
      const request = generation.current;
      void readImage(owner, event, file).then(src => {
        if (request === generation.current) { setFailed(false); setPreview(src); }
      }, () => { if (request === generation.current) setFailed(true); });
    };
    load();
    document.addEventListener("visibilitychange", load);
    return () => {
      document.removeEventListener("visibilitychange", load);
      clear();
    };
  }, [visible, owner, event, file.position, file.mime_type, file.available]);

  const unavailable = !file.available || failed;
  async function open() {
    // Recheck current authority even when the smaller view is still visible.
    const token = generation.current;
    setOpening(true);
    try {
      const src = await readImage(owner, event, file);
      if (token !== generation.current) return;
      setExpanded(src);
      dialog.current?.showModal();
    } catch {
      if (token === generation.current) {
        setPreview(undefined);
        setFailed(true);
      }
    } finally {
      if (token === generation.current) setOpening(false);
    }
  }
  return <div className="conversation-image" ref={frame}>
    {unavailable ? <div className="conversation-image-error">
      <ImageOff size={18} aria-hidden="true" />
      <span>Image unavailable<small>{file.name}</small></span>
    </div> : <>
      <button type="button" className="conversation-image-preview" aria-label={`Open image ${file.name}`}
        disabled={!preview || opening} onClick={() => void open()}>
        {preview ? <><img src={preview} alt={file.name} onError={() => setFailed(true)} />
          <span><Maximize2 size={16} aria-hidden="true" /></span></> : "Loading image…"}
      </button>
      <dialog ref={dialog} className="conversation-image-dialog" aria-label={file.name}
        onClose={() => setExpanded(undefined)}>
        <header><span>{file.name}</span><button type="button" aria-label="Close image"
          onClick={() => dialog.current?.close()}><X aria-hidden="true" size={20} /></button></header>
        {expanded && <img src={expanded} alt={file.name} />}
      </dialog>
    </>}
  </div>;
}

export function ConversationImages({ history, content }: { history: ImageHistory; content: string }) {
  const owner = useContext(ReadingOwner);
  if (!owner || history.owner !== owner) return null;
  // Only remove generated file labels at their exact attachment positions.
  // A bracketed filename typed into a caption is still ordinary text.
  const lines = content.split("\n");
  const first = lines.lastIndexOf("") + 1;
  const caption = lines.filter((line, i) => !history.files.some(file =>
    i === first + file.position && line === `[${file.name}]`)).join("\n").trimEnd();
  return <>
    <div className="conversation-images">
      {history.files.map(file => <ImageCard key={`${history.event}/${file.position}`} owner={owner}
        event={history.event} file={file} />)}
    </div>
    {caption && <div className="conversation-image-caption" dir="auto">{caption}</div>}
  </>;
}
