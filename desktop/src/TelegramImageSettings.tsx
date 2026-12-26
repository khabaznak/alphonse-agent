import { useEffect, useState } from "react";
import { daemonRequest } from "./api";
import { INTEGRATION_AUTHORITY_CHANGED } from "./integrationDiagnostic";

type Chat = { address_id: string; label: string; enabled: boolean };
type Access = { available: boolean; chats: Chat[] };

async function permissions(user: string, chat?: Chat) {
  const response = await daemonRequest<Access>("owner_image_permissions", {
    user, ...(chat && { address_id: chat.address_id, enabled: !chat.enabled }),
  });
  if (typeof response?.available !== "boolean" || !Array.isArray(response.chats)
    || response.chats.some(c => !c || typeof c.address_id !== "string"
      || typeof c.label !== "string" || typeof c.enabled !== "boolean")) throw new Error();
  return response;
}

export function TelegramImageSettings({ user }: { user: string }) {
  const [access, setAccess] = useState<Access>();
  const [notice, setNotice] = useState("");
  const [removing, setRemoving] = useState("");
  const [busy, setBusy] = useState(false);
  const [revision, reload] = useState(0);
  useEffect(() => {
    let active = true;
    void permissions(user).then(result => {
      if (active) setAccess(result);
    }).catch(() => { if (active) setNotice("Couldn’t check image permissions."); });
    return () => { active = false; };
  }, [user, revision]);

  async function change(chat: Chat) {
    setBusy(true);
    setNotice("");
    try {
      setAccess(await permissions(user, chat));
      setNotice(chat.enabled ? `Image saving stopped for ${chat.label} and saved copies removed from Desktop history.`
        : `New images from ${chat.label} will appear in Desktop history.`);
    } catch {
      setAccess(undefined);
      setNotice("Couldn’t confirm the change. Check permissions again before sharing photos.");
    } finally {
      setRemoving("");
      setBusy(false);
      window.dispatchEvent(new Event(INTEGRATION_AUTHORITY_CHANGED));
    }
  }
  return <section className="setting-group">
    <div className="setting-group-heading"><h3>Telegram images in Desktop history</h3>
      <p>Choose which private chats can save new photos on this device. Copies are encrypted and kept with the conversation until the message is deleted, access ends or you stop saving. This is separate from cloud processing.</p>
    </div>
    {access && !access.available && <p role="status">Secure storage is unavailable. You can still remove saved copies.</p>}
    {access?.chats.length === 0 && <p>Link a private Telegram chat to save images.</p>}
    {access?.chats.map(chat => <div className="settings-save-actions" key={chat.address_id}>
      <strong>{chat.label}</strong>
      {removing === chat.address_id ? <>
        <span>Remove saved photos from Desktop history? Telegram originals and backups are unaffected.</span>
        <button type="button" disabled={busy} onClick={() => change(chat)}>Stop and delete copies</button>
        <button type="button" className="secondary" disabled={busy} onClick={() => setRemoving("")}>Cancel</button>
      </> : <button type="button" className="secondary" disabled={busy || !!removing || (!chat.enabled && !access.available)}
        aria-label={(chat.enabled ? "Stop saving images from " : "Save new images from ") + chat.label}
        onClick={() => {
          setNotice("");
          if (chat.enabled) setRemoving(chat.address_id);
          else void change(chat);
        }}>
        {chat.enabled ? "Stop saving…" : "Save new images"}
      </button>}
    </div>)}
    {notice && <p role="status">{notice}</p>}
    {!access && notice && <button type="button" onClick={() => { setNotice(""); reload(n => n + 1); }}>Check again</button>}
  </section>;
}
