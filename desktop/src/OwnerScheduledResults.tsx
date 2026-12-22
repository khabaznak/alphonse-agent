import { useEffect, useRef, useState } from "react";
import { X } from "lucide-react";
import type { OwnerRequest } from "./ownerConversation";
import type { ChatMessage } from "./types";

export type ScheduledResult = {
  id: string; message: string; kind: "answer" | "question"; created_at: string; sequence: number;
};
export type PresentedResult = ScheduledResult & { acknowledged: boolean };

export function scheduledResultMessage(result: ScheduledResult): ChatMessage {
  return { id: `scheduled:${result.id}`, role: "assistant", content: result.message,
    source: "scheduled", created_at: result.created_at, sequence: result.sequence };
}

export function mergeScheduledResults(current: PresentedResult[], pending: ScheduledResult[],
  dismissed: ReadonlySet<string>): PresentedResult[] {
  const known = new Set(current.map(item => item.id));
  // A later poll may redact an earlier source. Keep the same delivery identity.
  const latest = new Map(pending.map(item => [item.id, item]));
  const next = current.map(item => {
    const fresh = latest.get(item.id);
    return fresh && item.message !== fresh.message ? { ...item, message: fresh.message } : item;
  });
  for (const result of pending) {
    if (!known.has(result.id) && !dismissed.has(result.id)) {
      next.push({ ...result, acknowledged: false });
      known.add(result.id);
    }
  }
  return next;
}

export function awaitingPresentation(results: PresentedResult[], visible: boolean,
  inFlight: ReadonlySet<string>): PresentedResult[] {
  return visible ? results.filter(item => !item.acknowledged && !inFlight.has(item.id)) : [];
}

function readQuiet(key: string) {
  try {
    const ids: unknown = JSON.parse(localStorage.getItem(key) || "[]");
    if (Array.isArray(ids)) return new Set<string>(ids.filter(id => typeof id === "string"));
  } catch { /* Without local storage, putting notices away still works for this session. */ }
  return new Set<string>();
}

/** Acknowledgement records presentation only. A dismissed notice can still need a retry. */
export function OwnerScheduledResults({ ownerId, request, active, onPresented, onReplacement }: {
  onReplacement?: (message: ChatMessage) => void;
  ownerId: string; request: OwnerRequest; active: boolean; onPresented: (message: ChatMessage) => void;
}) {
  const key = "alphonse.desktop.quietScheduled." + ownerId;
  const [quiet, setQuiet] = useState(() => readQuiet(key));
  const [results, setResults] = useState<PresentedResult[]>([]);
  const [tick, setTick] = useState(0);
  const polling = useRef(false);
  const inFlight = useRef(new Set<string>());
  const presented = useRef(new Map<string, string>());
  const retired = useRef(new Set<string>());
  const dialog = useRef<HTMLDialogElement>(null);
  const review = useRef<HTMLButtonElement>(null);
  const close = useRef<HTMLButtonElement>(null);
  const [sessionOnly, setSessionOnly] = useState(false);
  const [failed, setFailed] = useState(new Set<string>());

  // Drop the UI copy once both conditions hold, in either order.
  useEffect(() => {
    const done = new Set(results.filter(item => item.acknowledged && quiet.has(item.id)).map(item => item.id));
    if (!done.size) return;
    for (const id of done) {
      presented.current.delete(id);
      attempted.current.delete(id);
    }
    setResults(current => current.filter(item => !done.has(item.id)));
    setQuiet(current => new Set([...current].filter(id => !done.has(id))));
  }, [results, quiet]);

  // Persist IDs only while the daemon could offer them again. App keys this component by owner.
  useEffect(() => {
    try {
      const pending = [...quiet].filter(id => !retired.current.has(id));
      if (pending.length) localStorage.setItem(key, JSON.stringify(pending));
      else localStorage.removeItem(key);
      setSessionOnly(false);
    } catch {
      setSessionOnly([...quiet].some(id => !retired.current.has(id)));
    }
  }, [quiet, key]);

  useEffect(() => {
    if (!sessionOnly) return;
    const timeout = window.setTimeout(() => setSessionOnly(false), 8000);
    return () => window.clearTimeout(timeout);
  }, [sessionOnly]);

  useEffect(() => {
    if (!active) return;
    let mounted = true;
    const poll = async () => {
      if (polling.current) return;
      polling.current = true;
      try {
        const response = await request<{ results: ScheduledResult[] }>("owner_scheduled_results_list", {});
        if (mounted) setResults(current => mergeScheduledResults(current, response.results, retired.current));
      } catch {
        // Reconnect/poll later; no acknowledgement or scheduled work is replayed.
      } finally { polling.current = false; }
    };
    const refresh = () => { if (mounted) setTick(value => value + 1); };
    void poll();
    const timer = window.setInterval(() => { void poll(); refresh(); }, 5000);
    document.addEventListener("visibilitychange", refresh);
    return () => { mounted = false; window.clearInterval(timer); document.removeEventListener("visibilitychange", refresh); };
  }, [active, request]);

  const attempted = useRef(new Map<string, number>());
  useEffect(() => {
    if (!active || typeof document === "undefined") return;
    for (const item of results) {
      if (presented.current.has(item.id) && presented.current.get(item.id) !== item.message) {
        presented.current.set(item.id, item.message);
        onReplacement?.(scheduledResultMessage(item));
      }
    }
    for (const result of awaitingPresentation(results, document.visibilityState === "visible", inFlight.current)) {
      const id = result.id;
      // Other acknowledgements and UI updates must not trigger a retry storm.
      if (attempted.current.get(id) === tick) continue;
      attempted.current.set(id, tick);
      inFlight.current.add(id);
      if (!presented.current.has(id)) {
        onPresented(scheduledResultMessage(result));
        presented.current.set(id, result.message);
      }
      void request<{ status: string }>("owner_scheduled_result_ack", { id })
        .then(reply => {
          if (reply.status !== "client_acknowledged") throw new Error("unconfirmed");
          retired.current.add(id);
          setResults(current => current.map(item => item.id === id ? { ...item, acknowledged: true } : item));
          setFailed(current => current.has(id) ? new Set([...current].filter(value => value !== id)) : current);
        })
        .catch(() => setFailed(current => new Set(current).add(id)))
        .finally(() => inFlight.current.delete(id));
    }
  }, [active, results, request, onPresented, onReplacement, tick]);

  const visible = results.filter(item => !quiet.has(item.id));
  const answers = visible.filter(item => item.kind === "answer");
  const pending = visible.some(item => failed.has(item.id));
  const dismiss = (items: PresentedResult[]) => {
    setQuiet(previous => new Set([...previous, ...items.map(item => item.id)]));
    if (items.length === visible.length) {
      dialog.current?.close();
      review.current?.closest(".workspace-host")?.querySelector<HTMLElement>(".workspace-panel:not([hidden])")?.focus();
    } else if (dialog.current?.open) close.current?.focus();
    else review.current?.focus();
  };

  if (!active) return null;
  const warning = sessionOnly ? <span role="status">Cleared for now. I couldn’t save this choice, so notices may return after restart.</span> : null;
  if (!visible.length) return warning && <div className="scheduled-notices">{warning}</div>;
  return <section className="scheduled-notices" aria-label="Scheduled task results">
    {warning}
    <span role="status">{visible.length} scheduled {visible.length === 1 ? "result" : "results"}{pending && " · Sync pending"}</span>
    <button ref={review} type="button" onClick={() => dialog.current?.showModal()}>Review results</button>
    {answers.length > 0 && <button type="button" onClick={() => dismiss(answers)}>Clear {answers.length === 1 ? "answer" : "answers"}</button>}
    <dialog ref={dialog} aria-label="Scheduled task results">
      <header><h2>Scheduled task results</h2>
        <button type="button" ref={close} aria-label="Close results" onClick={() => dialog.current?.close()}><X size={18} /></button></header>
      <p>Clearing notices keeps the messages in Conversation. Questions stay open until you respond or dismiss them in Work.</p>
      {pending && <p role="status">I’ll keep trying to confirm delivery, even if you clear the notices. This won’t repeat the tasks.</p>}
      <div className="scheduled-list">{visible.map(item => <article key={item.id}>
        <strong>{item.kind === "question" ? "Question" : "Answer"} · {new Date(item.created_at).toLocaleString()}</strong>
        <p>{item.message}</p>
        {failed.has(item.id) && <small>Delivery unconfirmed</small>}
        <button type="button" onClick={() => dismiss([item])}>{item.kind === "question" ? "Hide notice" : "Dismiss"}</button>
      </article>)}</div>
      {answers.length > 1 && <button type="button" onClick={() => dismiss(answers)}>Clear all answers</button>}
    </dialog>
  </section>;
}
