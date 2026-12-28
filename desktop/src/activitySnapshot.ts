import type { A2uiSurface, AgUiEvent } from "./a2ui";
import type { ViewBase } from "./clientView";
import { projectTaskProgress } from "./taskProgress";
import type { ActivityEvent } from "./types";

type Row = { sequence?: number; event: AgUiEvent };
type Projection = ReturnType<typeof projectTaskProgress>;
type Cards = Projection & {
  tasks: Map<string, Projection>;
  ui: Projection;
  ids: string[];
};

export type ActivitySnapshot = {
  daemon_id?: string;
  events: ActivityEvent[];
  next_sequence?: number;
  next_ui_sequence?: number;
  ui_events?: Row[];
  status: { active_work: Record<string, string>; activity: { state?: string }; queue?: { ready?: number; processing?: number; retry_wait?: number } };
  cards?: Cards;
};

type ActivityRead = Omit<ActivitySnapshot, "cards"> & {
  progress_count?: number;
  base_revision?: number;
  removed_tasks?: string[];
  task_order?: string[];
  reuse_ui?: boolean;
};

export function activityStopped({ status }: ActivitySnapshot) {
  return ["idle", "error"].includes(status.activity.state || "idle") && !Object.keys(status.active_work).length
    && !status.queue?.processing && !status.queue?.ready && !status.queue?.retry_wait;
}

function invalid(): never {
  throw new Error("Activity could not be verified.");
}

const prefix = "task-progress:";
const operations = ["createSurface", "updateComponents", "updateDataModel", "deleteSurface"] as const;

function progressOperation({ event }: Row) {
  if (event?.type !== "CUSTOM" || event.name !== "a2ui.envelope") return;
  const value = event.value as { version?: string } & Partial<Record<typeof operations[number], { surfaceId: string }>>;
  if (value?.version !== "v0.9.1") return;
  const kind = operations.find(op => value[op]);
  if (!kind) return;
  const surface = value[kind]?.surfaceId;
  if (typeof surface === "string" && surface.startsWith(prefix)) {
    if (Object.keys(value).length !== 2) invalid();
    return { id: surface.slice(prefix.length), kind };
  }
}

// A task replacement is self-contained. Closures can arrive together at the
// end of the batch, and retain a finished work log until the task is evicted.
function replacements(rows: Row[]) {
  const groups = new Map<string, Row[]>();
  for (const row of rows) {
    const { id, kind } = progressOperation(row) ?? invalid();
    const group = groups.get(id) ?? [];
    if (!id || kind !== operations[group.length]) invalid();
    group.push(row);
    groups.set(id, group);
  }
  const tasks = new Map<string, Projection>();
  for (const [id, group] of groups) {
    const task = projectTaskProgress({}, {}, group, false);
    const card = task.surfaces[prefix + id] ?? task.archived[id];
    if (card?.dataModel.task_id !== id || (group.length === 4 && task.surfaces[prefix + id])) invalid();
    tasks.set(id, task);
  }
  return tasks;
}

export function checkedActivity(value: unknown, _watched: boolean, base?: ViewBase<ActivitySnapshot>): ActivitySnapshot {
  const data = value as ActivityRead;
  if (!data?.daemon_id || typeof data.daemon_id !== "string" || !data.status?.activity || !data.status.active_work ||
      !Array.isArray(data.events) || !Array.isArray(data.ui_events)) invalid();
  const { base_revision, progress_count, removed_tasks, task_order, reuse_ui, ui_events } = data;
  const previous = base_revision !== undefined ? base?.data.cards : undefined;
  if (base_revision !== undefined) {
    if (!previous || base_revision !== base?.revision || base.data.daemon_id !== data.daemon_id ||
        !Array.isArray(removed_tasks) || (reuse_ui !== undefined && typeof reuse_ui !== "boolean")) invalid();
  } else if (removed_tasks !== undefined || task_order !== undefined || reuse_ui !== undefined) invalid();

  const { daemon_id, events, next_sequence, next_ui_sequence, status } = data;
  const snapshot = { daemon_id, events, next_sequence, next_ui_sequence, status };
  // Older daemons always send a complete, unpartitioned UI journal.
  if (!previous && progress_count === undefined) return { ...snapshot, ui_events };
  if (progress_count === undefined || !Number.isSafeInteger(progress_count) || progress_count < 0 ||
      progress_count > ui_events.length || (reuse_ui && progress_count !== ui_events.length)) invalid();

  const other = ui_events.slice(progress_count);
  if (other.some(progressOperation)) invalid();
  const changed = replacements(ui_events.slice(0, progress_count));
  const tasks = new Map(previous?.tasks);
  for (const id of removed_tasks ?? []) {
    if (!tasks.delete(id) || changed.has(id)) invalid();
  }
  for (const [id, task] of changed) tasks.set(id, task);
  if (task_order !== undefined) {
    if (!Array.isArray(task_order) || task_order.length !== tasks.size || new Set(task_order).size !== tasks.size) invalid();
    for (const id of task_order) {
      const task = tasks.get(id);
      if (!task) invalid();
      tasks.delete(id);
      tasks.set(id, task);
    }
  }

  const ui = reuse_ui && previous ? previous.ui : projectTaskProgress({}, {}, other, false);
  const surfaces: Projection["surfaces"] = {};
  const archived: Projection["archived"] = {};
  for (const task of tasks.values()) {
    Object.assign(surfaces, task.surfaces);
    Object.assign(archived, task.archived);
  }
  Object.assign(surfaces, ui.surfaces);
  // A change to queue state alone can interrupt (or resume) working cards.
  // Keep that derived status out of the cached task projections.
  const progress = activityStopped(snapshot) ? projectTaskProgress(surfaces, archived, [], true) : { surfaces, archived };
  return { ...snapshot, cards: { tasks, ui, ids: [...tasks.keys()], ...progress } };
}
