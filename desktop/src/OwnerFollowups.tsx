export type OwnerFollowup = {
  id: string; prompt: string; status: "queued" | "released" | "completed" | "needs_attention";
  can_remove: boolean; request_status?: string; predecessor_message_id?: string;
};

export function OwnerFollowups({ items, onRemove, history, onMove }: {
  items: OwnerFollowup[]; onRemove: (id: string) => void;
  history?: boolean; onMove?: (item: OwnerFollowup) => void;
}) {
  if (!items.length) return null;
  const title = history ? "Follow-up messages" : "Messages to send later";
  return <section className="composer-hint" aria-label={title}><h3>{title}</h3>
    {items.map(item => <p key={item.id}>
      <strong>{item.prompt || "Follow-up"}</strong> · {item.status === "needs_attention"
        ? item.can_remove ? "Still queued. This can send if the previous answer is confirmed." : "I can’t confirm the outcome."
        : { queued: "Waiting for the previous answer", released: "Processing", completed: "Completed" }[item.status]}
      {item.can_remove && <> <button type="button" onClick={() => onRemove(item.id)}>Remove</button></>}
      {item.status === "needs_attention" && onMove && <> <button type="button" onClick={() => onMove(item)}>{history ? "Show again" : "Move to history"}</button></>}
    </p>)}
  </section>;
}
