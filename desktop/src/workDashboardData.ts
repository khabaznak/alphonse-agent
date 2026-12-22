import { agendaEntriesByDay, agendaRange, dayInZone, type AgendaResult } from "./agendaDates";
import type { Project } from "./types";
import type { WorkItem } from "./WorkOverview";
import type { DashboardOccurrence } from "./WorkDashboardAgenda";

export type DashboardMember = { user_id: string; display_name: string; initials?: string };
export type DashboardProject = Pick<Project, "project_id" | "owner_user_id" | "name" | "description" | "visibility" | "status" | "is_system_home">;
export type DashboardKind = DashboardOccurrence["kind"];

type DashboardWorkItem = WorkItem & {
  kind?: "ongoing" | "event";
  short_title?: string;
  description?: string;
  trigger?: string;
  timing?: string;
  expired_question_at?: string;
};

export type DashboardSchedule = {
  scheduled_task_id: string;
  owner_user_id: string;
  project_id: string;
  name: string;
  short_title?: string;
  description?: string;
  schedule: { kind: string; run_at?: string; rrule?: string; dtstart?: string; until?: string };
  timezone?: string;
  job_kind?: string;
  status: string;
  updated_at?: string;
  next_run_at?: string | null;
  last_run_at?: string | null;
  timing?: "due" | "start";
  success_condition?: string;
  reminder_message?: string;
  reminder_recipient_user_id?: string;
  delivery?: string;
};

type DashboardEvent = {
  automation_id: string;
  owner_user_id: string;
  project_id: string;
  name: string;
  short_title?: string;
  description?: string;
  status: string;
  event_type: string;
  updated_at?: string;
};

export type DashboardResponse = {
  project_checks_available?: boolean;
  members: DashboardMember[];
  projects: DashboardProject[];
  work_items: DashboardWorkItem[];
  project_summaries: Record<string, { total: number; completed: number }>;
  schedules: DashboardSchedule[];
  events: DashboardEvent[];
  truncated: boolean;
  open_work_truncated?: boolean;
  unavailable: string[];
};

export type DashboardReminder = { id: string; message: string; due_at: string; state: "pending" | "offered"; paused?: boolean; series_id?: string };

export type DashboardTask = {
  id: string;
  name: string;
  shortTitle?: string;
  ownerId: string;
  projectId?: string;
  description?: string;
  kind: DashboardKind;
  status: string;
  closed?: boolean;
  timing?: string;
  trigger?: string;
  delivery?: string;
  message?: string;
  latest?: string;
  conversationDay?: string | null;
  questionTaskId?: string;
  scheduleId?: string;
  source?: string;
  updatedAt?: string;
  blockedCriterion?: string;
  expiredQuestionAt?: string;
};

export type DashboardSlot = DashboardOccurrence & {
  task: DashboardTask;
  timing: string;
  questionId?: string;
};

export type DashboardEvidence = { tone: "active" | "blocked" | "expired"; label: string; detail?: string };

type QuestionWindow = { id: string; taskId?: string; expiresAt?: string };

export const workKindLabel: Record<DashboardKind, string> = {
  appointment: "Appointment", recurring: "Recurring", success: "Repeats until done",
  dated: "One-time task", adhoc: "One-time task", event: "Event-triggered", ongoing: "Ongoing",
};

export function statusName(status: string): string {
  return ({
    queued: "Queued", pending: "Pending", enqueued: "Queued", claimed: "Preparing",
    running: "In progress", processing: "In progress", response_pending: "Delivering result",
    retry_wait: "Retry scheduled", waiting_user: "Awaiting input",
    done: "Done", succeeded: "Done", completed: "Done", active: "Scheduled", paused: "Paused",
    armed: "Armed", enabled: "Armed", monitoring: "Monitoring", failed: "Failed", cancelled: "Cancelled",
    delivered: "Sent", unconfirmed: "Delivery unconfirmed", delivery_failed: "Delivery failed",
  } as Record<string, string>)[status] ?? status;
}

export function ownerInitials(name: string) {
  const parts = name.trim().split(/\s+/);
  return (parts.length > 1 ? parts[0][0] + parts.at(-1)![0] : name.slice(0, 2)).toLocaleUpperCase();
}

export function formatDashboardDay(day: string, full = false) {
  return new Intl.DateTimeFormat("en-US", {
    timeZone: "UTC", weekday: "long", month: full ? "long" : "short", day: "numeric", ...(full ? { year: "numeric" } : {}),
  }).format(new Date(`${day}T12:00:00Z`));
}

function clock(at: string, timezone: string) {
  const date = new Date(at);
  return Number.isFinite(date.valueOf())
    ? new Intl.DateTimeFormat("en-GB", { timeZone: timezone, hour: "2-digit", minute: "2-digit" }).format(date) : "";
}

export function dashboardTimezone(timezone: string) {
  return timezone === "UTC" ? timezone : timezone.split("/").at(-1)!.replaceAll("_", " ");
}

function dateTime(at: string, timezone: string) {
  const time = clock(at, timezone);
  return time ? `${formatDashboardDay(dayInZone(timezone, new Date(at)))} · ${time}` : "";
}

function recurrenceLabel(schedule: DashboardSchedule, timezone: string) {
  const zone = schedule.timezone || timezone;
  if (schedule.success_condition) return schedule.success_condition;
  if (schedule.schedule.kind === "once" && schedule.schedule.run_at) return dateTime(schedule.schedule.run_at, zone);
  if (schedule.next_run_at) return `Next scheduled run ${dateTime(schedule.next_run_at, zone)}`;
  return schedule.schedule.kind === "rrule" ? "Saved recurring schedule" : undefined;
}

function scheduleTask(schedule: DashboardSchedule, timezone: string, members: Map<string, string>): DashboardTask {
  const timing = recurrenceLabel(schedule, timezone);
  const recipient = members.get(schedule.reminder_recipient_user_id || schedule.owner_user_id);
  return {
    id: `schedule:${schedule.scheduled_task_id}`, scheduleId: schedule.scheduled_task_id, name: schedule.name,
    shortTitle: schedule.short_title, ownerId: schedule.owner_user_id, projectId: schedule.project_id,
    description: schedule.description === schedule.reminder_message ? undefined : schedule.description,
    kind: schedule.success_condition ? "success" : schedule.job_kind === "project_check" ? "ongoing" : schedule.schedule.kind === "rrule" ? "recurring" : "dated",
    status: statusName(schedule.status), closed: ["completed", "cancelled", "failed"].includes(schedule.status),
    timing, trigger: schedule.reminder_message ? schedule.schedule.kind === "rrule" ? "At each scheduled time" : timing : undefined,
    message: schedule.reminder_message,
    delivery: schedule.reminder_message ? [schedule.delivery || "Reminder message", recipient && `to ${recipient}`].filter(Boolean).join(" ") : undefined,
    latest: schedule.last_run_at ? `Last run ${dateTime(schedule.last_run_at, timezone)}` : undefined,
    updatedAt: schedule.updated_at,
  };
}

function reminderTask(reminder: DashboardReminder, actor: string, memberName: string, timezone: string): DashboardTask {
  const timing = reminder.paused ? "Paused" : dateTime(reminder.due_at, timezone);
  return {
    id: `reminder:${reminder.id}`, name: "Send a Desktop reminder", ownerId: actor, kind: reminder.series_id ? "recurring" : "dated",
    status: reminder.paused ? "Paused" : reminder.state === "offered" ? "Pickup unconfirmed" : "Scheduled", timing, trigger: timing,
    message: reminder.message, delivery: `Private Desktop reminder to ${memberName}`, source: "Desktop reminder",
  };
}

function projectedStatus(kind: string, status: string | null, scheduleStatus: string, timestamp: number) {
  if (status) {
    if (["completed", "succeeded", "done"].includes(status)) return "Run recorded";
    return statusName(status);
  }
  if (["paused", "cancelled", "failed"].includes(scheduleStatus)) return statusName(scheduleStatus);
  if (kind === "execution" || timestamp < Date.now()) return "No run recorded";
  return "Planned";
}

function slotTone(status: string): DashboardOccurrence["statusTone"] {
  if (["Run recorded", "Sent"].includes(status)) return "done";
  if (status === "On the calendar") return "appointment";
  if (status === "In progress") return "active";
  if (status === "Question expired") return "expired";
  if (["No run recorded", "Pickup unconfirmed", "Delivery unconfirmed", "Delivery failed", "Failed", "Needs your reply"].includes(status)) return "waiting";
  return undefined;
}

export function buildDashboard(
  response: DashboardResponse | undefined, agenda: AgendaResult | undefined, reminders: DashboardReminder[],
  actor: string, memberName: string, timezone: string, start: string, scope: string, questions: QuestionWindow[] = [],
) {
  const members = new Map((response?.members || []).map(person => [person.user_id, person.display_name]));
  const memberInitials = new Map((response?.members || []).map(person => [person.user_id, person.initials]));
  members.set(actor, memberName || members.get(actor) || actor);
  const inScope = (owner: string) => !scope || owner === scope;
  const projects = (response?.projects || []).filter(project => !project.is_system_home && project.status === "active");
  const closedProjects = new Set((response?.projects || []).filter(project => project.status === "completed" || project.status === "archived")
    .map(project => project.project_id));
  const projectNames = new Map(projects.map(project => [project.project_id, project.name]));
  const schedules = new Map((response?.schedules || []).map(schedule => [schedule.scheduled_task_id, schedule]));
  const scheduledTasks = new Map([...schedules].map(([id, schedule]) => [id, scheduleTask(schedule, timezone, members)]));
  const privateReminders = reminders.map(reminder => [reminder, reminderTask(reminder, actor, members.get(actor)!, timezone)] as const);
  const work: DashboardTask[] = (response?.work_items || []).map(item => ({
    id: `task:${item.task_id}`, name: item.goal, shortTitle: item.short_title, ownerId: item.owner_user_id,
    projectId: item.everyday ? undefined : item.project_id, kind: item.kind || "adhoc", status: statusName(item.status),
    closed: ["done", "completed", "cancelled", "failed"].includes(item.status),
    timing: item.timing || (item.kind === "ongoing" ? "Ongoing" : item.kind === "event" ? undefined : "No date available"),
    trigger: item.trigger, description: item.description || item.next_action,
    conversationDay: item.conversation_day, questionTaskId: item.task_id, updatedAt: item.updated_at,
    blockedCriterion: item.criteria?.find(criterion => criterion.status === "blocked")?.statement,
    expiredQuestionAt: item.expired_question_at,
  }));
  const events: DashboardTask[] = (response?.events || []).map(event => ({
    id: `event:${event.automation_id}`, name: event.name, shortTitle: event.short_title, ownerId: event.owner_user_id, projectId: event.project_id,
    description: event.description, kind: "event", status: event.status === "active" ? "Armed" : statusName(event.status),
    trigger: event.event_type, closed: ["cancelled", "failed", "completed"].includes(event.status), updatedAt: event.updated_at,
  }));
  const newestFirst = (a: DashboardTask, b: DashboardTask) => (b.updatedAt || "").localeCompare(a.updatedAt || "");
  const openTasks = work
    .filter(task => inScope(task.ownerId) && !task.closed && (!task.projectId || !closedProjects.has(task.projectId)))
    .sort(newestFirst);
  const tasks = [...work, ...scheduledTasks.values(), ...events, ...privateReminders.map(([, item]) => item)]
    .filter(task => inScope(task.ownerId))
    .sort(newestFirst);
  const days = agendaRange(start, "Week").days;
  const slots: DashboardSlot[] = [];
  const addSlot = (id: string, day: string, task: DashboardTask, at: string, relation: string, status: string, allDay = false, end?: string, questionId?: string) => {
    if (!inScope(task.ownerId)) return;
    const time = allDay ? "All day" : clock(at, timezone);
    const ends = end && clock(end, timezone);
    const name = members.get(task.ownerId);
    slots.push({
      id, day, time, order: allDay ? -1 : Date.parse(at), relation: ends ? `To ${ends}` : relation,
      title: task.name, shortTitle: task.shortTitle,
      detail: task.kind === "appointment" ? task.source : [projectNames.get(task.projectId || ""), workKindLabel[task.kind]].filter(Boolean).join(" · "),
      owner: name ? { name, initials: memberInitials.get(task.ownerId) || ownerInitials(name), variant: task.ownerId === actor ? "primary" : "shared" } : undefined,
      kind: task.kind, status, statusTone: slotTone(status), task, timing: ends ? `${time}–${ends}` : time, questionId,
    });
  };
  if (agenda) for (const [day, entries] of agendaEntriesByDay(agenda, days, timezone)) {
    for (const entry of entries) {
      if (entry.source === "google") {
        const event = entry.item;
        const task: DashboardTask = {
          id: `calendar:${event.id}`, name: event.title, shortTitle: event.short_title, ownerId: event.owner_user_id || actor,
          status: "On the calendar", kind: "appointment", source: event.calendar_name || "Google Calendar",
        };
        addSlot(`${task.id}:${day}`, day, task, event.start, "Appointment", task.status, event.all_day, event.end_unspecified || event.all_day ? undefined : event.end);
      } else {
        const occurrence = entry.item;
        const schedule = schedules.get(occurrence.scheduled_task_id);
        const saved = scheduledTasks.get(occurrence.scheduled_task_id);
        const task: DashboardTask = saved || {
          id: `schedule:${occurrence.scheduled_task_id}`, scheduleId: occurrence.scheduled_task_id, name: occurrence.name,
          ownerId: actor, projectId: occurrence.project_id, kind: occurrence.recurrence?.kind === "rrule" ? "recurring" : "dated",
          status: statusName(occurrence.schedule_status),
        };
        const relation = occurrence.kind === "execution" ? "Actual execution"
          : schedule?.timing === "due" ? "Due"
          : task.kind === "success" ? "Next check"
          : schedule?.schedule.kind === "rrule" || task.kind === "recurring" ? "Recurring"
          : task.message ? "Reminder" : "Starts";
        addSlot(occurrence.id, day, task, occurrence.at, relation,
          projectedStatus(occurrence.kind, occurrence.execution_status, occurrence.schedule_status, Date.parse(occurrence.at)));
      }
    }
  }
  for (const [reminder, task] of privateReminders) {
    if (reminder.paused || !Number.isFinite(Date.parse(reminder.due_at))) continue;
    const day = dayInZone(timezone, new Date(reminder.due_at));
    if (days.includes(day)) addSlot(task.id, day, task, reminder.due_at, "Reminder", reminder.state === "pending" ? "Planned" : "Pickup unconfirmed");
  }
  // Question cutoffs come from a live question or a recorded expiry. A
  // scheduled time passing with no execution does not establish expiry.
  const visibleTasks = new Map(tasks.filter(task => task.questionTaskId).map(task => [task.questionTaskId, task]));
  const liveTaskIds = new Set(questions.map(question => question.taskId));
  for (const question of questions) {
    const task = visibleTasks.get(question.taskId);
    const at = question.expiresAt;
    if (!task || !at || !(Date.parse(at) > Date.now())) continue;
    const day = dayInZone(timezone, new Date(at));
    if (days.includes(day)) addSlot(`reply:${question.id}`, day, task, at, "Reply by", "Needs your reply", false, undefined, question.id);
  }
  for (const task of tasks) {
    const at = task.expiredQuestionAt;
    if (!at || !Number.isFinite(Date.parse(at)) || liveTaskIds.has(task.questionTaskId)) continue;
    const day = dayInZone(timezone, new Date(at));
    if (days.includes(day)) addSlot(`expired:${task.id}`, day, task, at, "Reply window", "Question expired");
  }
  return {
    members, tasks, openTasks, slots,
    projects: projects.filter(project => !scope || project.owner_user_id === scope || tasks.some(task => task.projectId === project.project_id)),
  };
}
