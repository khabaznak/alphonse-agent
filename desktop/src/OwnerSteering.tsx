export type OwnerSteer = {
  id: string; prompt: string; status: string; can_remove: boolean;
  remove_blocked_reason?: string | null; request_active?: boolean; request_status?: string;
};

export function OwnerSteering({items, onRemove, history, onMove}: {
  items: OwnerSteer[]; onRemove: (id: string) => void;
  history?: boolean; onMove?: (item: OwnerSteer) => void;
}) {
  if (!items.length) return null;
  const title = history ? "Task updates" : "Updates to current task";
  return <section className="composer-hint" aria-label={title}><h3>{title}</h3>
    {items.map(item => <p key={item.id}>
      <strong>{item.prompt || "Task update"}</strong> · {item.status === "accepted" ? "Received · waiting to be considered"
        : item.status === "included_in_planning" ? "Included in planning" : "I can’t confirm whether this was used."}
      {item.can_remove ? <> <button type="button" onClick={() => onRemove(item.id)}>Remove update</button></>
        : item.remove_blocked_reason === "dependent_followups" && " Kept for dependent follow-ups."}
      {item.status === "needs_attention" && onMove && <> <button type="button" onClick={() => onMove(item)}>{history ? "Show again" : "Move to history"}</button></>}
    </p>)}
    {items.some(item => item.can_remove) && <p>Removing an update can remove context needed by later messages.</p>}
  </section>;
}
