import { useState } from "react";

const pageSize = 25;

/** Keep the same page during polling and edits. Cancelling the last item reveals the previous page. */
export function useReminderPages<T>(items: T[] = []) {
  const [page, setPage] = useState(0);
  const last = Math.max(0, Math.ceil(items.length / pageSize) - 1);
  const current = Math.min(page, last);
  const start = current * pageSize;
  const rows = items.slice(start, start + pageSize);
  const controls = last > 0 && <nav className="time-row" aria-label="Reminder pages">
    <button type="button" disabled={!current} onClick={() => setPage(current - 1)}>Previous</button>
    <small aria-live="polite">{start + 1}–{start + rows.length} of {items.length}</small>
    <button type="button" disabled={current === last} onClick={() => setPage(current + 1)}>Next</button>
  </nav>;
  return { rows, controls };
}
