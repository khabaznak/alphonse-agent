import { useRef, useState } from "react";
import { OwnerFollowups, type OwnerFollowup } from "./OwnerFollowups";
import { OwnerSavedDrafts, type OwnerSavedDraft } from "./OwnerSavedDrafts";
import { OwnerSteering, type OwnerSteer } from "./OwnerSteering";
import "./OwnerComposerMessages.css";

// Only remember which warning the owner put away on this device. No message
// content, delivery outcome or queue mutation belongs in this preference.
function warning(item: OwnerSteer | OwnerFollowup) {
  return JSON.stringify([item.id, item.status, item.request_status, item.can_remove,
    "predecessor_message_id" in item ? item.predecessor_message_id : null,
    "remove_blocked_reason" in item ? item.remove_blocked_reason : null]);
}

function readWarnings(key: string): Set<string> {
  try {
    const saved = JSON.parse(window.localStorage.getItem(key) ?? "[]");
    if (Array.isArray(saved)) return new Set(saved.filter(value => typeof value === "string"));
  } catch { /* If preferences are unavailable, show every warning. */ }
  return new Set();
}

type Props = {
  user: string; drafts: OwnerSavedDraft[]; steering: OwnerSteer[]; followups: OwnerFollowup[];
  prompt: string; mediaPending?: boolean; onRestore: (draft: OwnerSavedDraft) => void;
  onCheck: (draft: OwnerSavedDraft) => void; onDelete: (draft: OwnerSavedDraft) => void;
  onRemoveUpdate: (id: string) => void; onRemoveFollowup: (id: string) => void;
};

export function OwnerComposerMessages(props: Props) {
  return <Messages key={props.user} {...props} />;
}

function Messages({user, drafts, steering, followups, prompt, mediaPending, onCheck, onRestore, onDelete, onRemoveUpdate, onRemoveFollowup}: Props) {
  const key = "alphonse.desktop.reviewedMessages." + user;
  const [reviewed, setReviewed] = useState(() => readWarnings(key));
  const [error, setError] = useState("");
  const summary = useRef<HTMLElement>(null);
  const wasReviewed = (item: OwnerSteer | OwnerFollowup) => item.status === "needs_attention" && reviewed.has(warning(item));
  function move(item: OwnerSteer | OwnerFollowup) {
    const updated = new Set(reviewed);
    if (wasReviewed(item)) updated.delete(warning(item));
    else updated.add(warning(item));
    try {
      window.localStorage.setItem(key, JSON.stringify([...updated]));
      setReviewed(updated);
      setError("");
      window.requestAnimationFrame(() => summary.current?.focus());
    } catch {
      setError("I couldn’t save this choice on this device. Try again.");
    }
  }
  const inHistory = (item: OwnerFollowup) => item.status === "completed" || wasReviewed(item);
  const pastUpdate = (item: OwnerSteer) => wasReviewed(item) || (item.status === "included_in_planning" &&
    (item.request_active === false || item.can_remove || item.request_status === "client_acknowledged" || item.request_status === "completed"));
  const saved = drafts.filter(item => item.resolution === "submitted");
  const previous = followups.filter(inHistory);
  const updates = steering.filter(pastUpdate);
  const entries = previous.length + updates.length + saved.length;
  const actions = {prompt, mediaPending, onRestore, onCheck, onDelete};
  if (!steering.length && !followups.length && !drafts.length) return null;
  return <div className="owner-composer-messages">
    {error && <p role="alert">{error}</p>}
    <OwnerSavedDrafts {...actions} items={drafts.filter(item => item.resolution !== "submitted")} />
    <OwnerSteering items={steering.filter(item => !pastUpdate(item))} onRemove={onRemoveUpdate} onMove={move} />
    <OwnerFollowups items={followups.filter(item => !inHistory(item))} onRemove={onRemoveFollowup} onMove={move} />
    {[...steering, ...followups].some(item => item.status === "needs_attention" && !wasReviewed(item)) &&
      <p>Moving a warning to history only hides it on this device. It won’t send or cancel anything.</p>}
    {entries > 0 && <details>
      <summary ref={summary}>Message history · {entries} {entries === 1 ? "entry" : "entries"}</summary>
      <OwnerSteering history items={updates} onRemove={onRemoveUpdate} onMove={move} />
      <OwnerFollowups history items={previous} onRemove={onRemoveFollowup} onMove={move} />
      {!!saved.length && <OwnerSavedDrafts {...actions} items={saved} />}
    </details>}
  </div>;
}
