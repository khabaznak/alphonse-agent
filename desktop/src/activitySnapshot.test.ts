import { expect, it } from "vitest";
import { DESKTOP_CATALOG_ID } from "./a2ui";
import { checkedActivity } from "./activitySnapshot";
import { projectTaskProgress } from "./taskProgress";

const row = (value: object) => ({ event: { type: "CUSTOM", name: "a2ui.envelope", value: { version: "v0.9.1", ...value } } });
function progress(id: string, status = "running") {
  const surfaceId = "task-progress:" + id;
  return [
    row({ createSurface: { surfaceId, catalogId: DESKTOP_CATALOG_ID } }),
    row({ updateComponents: { surfaceId, components: [{ id: "summary", component: "Text", text: "Check " + id }] } }),
    row({ updateDataModel: { surfaceId, path: "/", value: { status, task_id: id, updated_at: "2026-12-28T18:01:00Z" } } }),
  ];
}
const close = (id: string) => row({ deleteSurface: { surfaceId: "task-progress:" + id } });
const schedule = row({ createSurface: { surfaceId: "scheduled-task:lunch", catalogId: DESKTOP_CATALOG_ID } });
const status = { active_work: {}, activity: { state: "working" } };
const read = (rows: ReturnType<typeof row>[]) => ({
  events: [], daemon_id: "one", status, ui_events: rows, progress_count: rows.length,
});

it("replaces, interrupts, resumes and evicts activity with the same cards as a complete snapshot", () => {
  const tasks = [...progress("a"), ...progress("b", "completed"), ...progress("c", "completed"), close("c"), close("b")];
  const data = checkedActivity({ ...read(tasks), ui_events: [...tasks, schedule] }, true);
  expect(data.cards).toMatchObject(projectTaskProgress({}, {}, [...tasks, schedule], false));
  const stopped = checkedActivity({ ...read([]), status: { ...status, activity: { state: "idle" } },
    base_revision: 1, reuse_ui: true, removed_tasks: [] }, true, { revision: 1, data });
  expect(stopped.cards!.archived.a.dataModel.status).toBe("interrupted");
  expect(stopped.cards!.ui).toBe(data.cards!.ui);
  const resumed = checkedActivity({ ...read([...progress("b"), ...progress("d")]), base_revision: 2,
    removed_tasks: ["c"], task_order: ["b", "a", "d"] }, true, { revision: 2, data: stopped });
  expect(resumed.cards!.ids).toEqual(["b", "a", "d"]);
  expect(resumed.cards!.surfaces["task-progress:a"]).toBe(data.cards!.surfaces["task-progress:a"]);
  expect(resumed.cards!.archived).toEqual({});
  expect(resumed.cards!.surfaces["scheduled-task:lunch"]).toBeUndefined();
  expect(resumed.cards).toMatchObject(projectTaskProgress({}, {}, [...progress("b"), ...progress("a"), ...progress("d")], false));
  const empty = checkedActivity(read([]), true, { revision: 3, data: resumed });
  expect(empty.cards).toMatchObject({ ids: [], surfaces: {}, archived: {} });
});

it("requires an exact prior snapshot, complete task replacements and a consistent order", () => {
  const data = checkedActivity(read(progress("a")), true);
  const patch = { ...read(progress("b")), base_revision: 1, removed_tasks: [] };
  expect(() => checkedActivity(patch, true)).toThrow();
  for (const change of [
    { base_revision: 0 }, { daemon_id: "two" }, { progress_count: -1 }, { progress_count: 0 }, { progress_count: 2 },
    { task_order: ["a", "a"] }, { task_order: ["a", "c"] }, { removed_tasks: ["b"] },
    { ui_events: [...progress("b"), schedule], reuse_ui: true },
  ]) expect(() => checkedActivity({ ...patch, ...change }, true, { revision: 1, data })).toThrow();
});

it.each([200, 2000])("reuses all surviving archived cards with %i prior tasks", count => {
  const ids = Array.from({ length: count }, (_, i) => String(i));
  const full = read([...ids.flatMap(id => progress(id, "completed")), ...ids.map(close)]);
  const next = { ...read([...progress("fresh", "completed"), close("fresh")]), base_revision: 1, reuse_ui: true,
    removed_tasks: count === 2000 ? ["0"] : [] };
  const start = performance.now();
  const data = checkedActivity(full, true);
  const loaded = performance.now();
  const result = checkedActivity(next, true, { revision: 1, data });
  const updated = performance.now();
  console.info(`Projected ${count} prior tasks in ${(loaded - start).toFixed(2)} ms. One replacement took ${(updated - loaded).toFixed(2)} ms.`);
  expect(result.cards!.ids).toEqual([...ids.slice(next.removed_tasks.length), "fresh"]);
  expect(result.cards!.archived.fresh.dataModel.status).toBe("completed");
  if (count === 2000) expect(result.cards!.archived["0"]).toBeUndefined();
  expect(ids.slice(next.removed_tasks.length).every(id => result.cards!.archived[id] === data.cards!.archived[id])).toBe(true);
});

it("keeps an unanchored task on its original day over a midnight change and reconnect", () => {
  const first = "2026-12-28T23:56:00Z";
  const updated = "2026-12-29T00:03:00Z";
  const start = checkedActivity(read(progress("gate")), true);
  const rows = progress("gate");
  rows[2] = row({ updateDataModel: { surfaceId: "task-progress:gate", path: "/", value: {
    task_id: "gate", status: "running", updated_at: updated, first_activity_at: first,
  } } });
  const delta = checkedActivity({ ...read(rows), base_revision: 1, removed_tasks: [] }, true, { revision: 1, data: start });
  for (const result of [delta, checkedActivity(read(rows), true)]) {
    expect(result.cards!.surfaces["task-progress:gate"].dataModel).toMatchObject({
      first_activity_at: first, updated_at: updated,
    });
  }
});
