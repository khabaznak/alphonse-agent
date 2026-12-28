import { useCallback, useEffect, useId, useLayoutEffect, useRef, useState, type ReactNode, type RefObject } from "react";
import { agendaRange, dayInZone, type AgendaResult } from "./agendaDates";
import { daemonRequest } from "./api";
import { useClientView } from "./clientView";
import { useReminders } from "./reminderWatch";
import { questionPreview } from "./ownerQuestions";
import { CommitmentBanner, CommitmentPanel, scheduleReviewStatus, type Commitment, type CommitmentReview } from "./CommitmentReview";
import { WorkDashboardAgenda, type DashboardOccurrence } from "./WorkDashboardAgenda";
import { WorkDashboardIcon, workDashboardKindIcons } from "./WorkDashboardIcon";
import { buildDashboard, dashboardTimezone, formatDashboardDay, ownerInitials, workKindLabel, type DashboardEvidence, type DashboardKind, type DashboardReminder, type DashboardResponse, type DashboardSlot, type DashboardTask } from "./workDashboardData";
import "./work-dashboard.css";

export type DashboardQuestion = {
  id: string;
  kind: "task" | "owner";
  message: string;
  title?: string;
  taskId?: string;
  projectId?: string;
  context?: string;
  expiresAt?: string;
  revision?: string;
  choices?: string[];
  canDismiss?: boolean;
};

export type DashboardDestination =
  | { kind: "commitments"; item?: Commitment }
  | { kind: "attention" | "tasks" }
  | { kind: "project" | "task" | "schedule" | "manage-schedules" | "manage-project"; id: string };

type DialogView =
  | DashboardDestination
  | { kind: "question"; id: string }
  | { kind: "occurrence"; occurrence: DashboardSlot };

type Range = { start: string; end: string };
type DialogOpener = { element: HTMLElement; occurrence?: string; placement?: string };
const genericQuestionTitle = "Question from Alphonse";

function findOpener(root: HTMLElement | null, source: DialogOpener | null) {
  if (source?.element.isConnected && source.element.getClientRects().length) return source.element;
  if (!root || !source?.occurrence) return null;
  const visible = Array.from(root.querySelectorAll<HTMLButtonElement>("[data-work-occurrence]"))
    .filter(button => button.dataset.workOccurrence === source.occurrence && button.getClientRects().length);
  return visible.find(button => button.dataset.agendaPlacement === source.placement) ?? visible[0] ?? null;
}

type CalendarOverlay = Pick<AgendaResult, "calendar_source_status" | "calendar_event_status" | "calendar_events" | "timezone" | "owner_scope"> &
  { start_day: string; end_day: string };

function useDashboardAgenda(user: string, timezone: string, range: Range, active: boolean) {
  const scope = { start_day: range.start, end_day: range.end };
  const params = { actor_user_id: user, ...scope };
  function belongsToView(data: CalendarOverlay) {
    return data?.start_day === scope.start_day && data.end_day === scope.end_day
      && data.timezone === timezone && Array.isArray(data.owner_scope) && data.owner_scope.length === 1 && data.owner_scope[0] === user;
  }
  const local = useClientView<AgendaResult>({
    user, view: "agenda", scope, timezone,
    readLegacy: () => daemonRequest("agenda", { ...params, include_calendar_events: true }),
    check: (value, watched) => {
      const data = value as AgendaResult & CalendarOverlay;
      if (!Array.isArray(data?.items) || !Array.isArray(data.unavailable_sources)
        || (watched && (!belongsToView(data) || data.calendar_events !== undefined))) throw new Error("Invalid agenda");
      return data;
    },
  }, active);
  // A local revision never fetches provider data. Keep its existing cadence
  // separate and withhold calendar rows until the range and owner match.
  const calendar = useClientView<CalendarOverlay>({
    user, view: "calendar", scope, timezone, periodic: true,
    readLegacy: () => daemonRequest("desktop_calendar_overlay", params),
    check: value => {
      const data = value as CalendarOverlay;
      if (!belongsToView(data) || (data.calendar_events !== undefined &&
        (!Array.isArray(data.calendar_events) || data.calendar_events.some(item => item.owner_user_id && item.owner_user_id !== user)))) {
        throw new Error("Calendar audience mismatch");
      }
      return data;
    },
  }, active && !local.legacy && !!local.data);
  const result: AgendaResult | undefined = !local.data || local.legacy ? local.data : {
    ...local.data,
    calendar_source_status: calendar.failed ? "unavailable" : calendar.data?.calendar_source_status,
    calendar_event_status: calendar.data?.calendar_event_status,
    calendar_events: calendar.data?.calendar_events,
  };
  const pending = !!local.data && !local.legacy && !calendar.data && !calendar.failed;
  const incomplete = !!(result?.truncated || result?.unavailable_sources.length ||
    result?.calendar_source_status === "unavailable" || (result?.calendar_source_status === "connected"
      && result.calendar_event_status !== "complete"));
  return {
    record: result || local.failed ? { result, failed: local.failed, pending, incomplete, calendarFailed: calendar.failed } : undefined,
    retry() { local.retry(); if (calendar.failed) calendar.retry(); },
  };
}

function WorkIcon({ kind }: { kind: keyof typeof workDashboardKindIcons }) {
  return <span className={`wd-item-icon wd-${kind}`}><WorkDashboardIcon name={workDashboardKindIcons[kind]} /></span>;
}

function Person({ name, initials, shared }: { name: string; initials?: string; shared?: boolean }) {
  return <span className="wd-owner" aria-label={`For ${name}`} title={`For ${name}`}>
    <span className={`wd-avatar${shared ? " wd-shared" : ""}`} aria-hidden="true">{initials || ownerInitials(name)}</span>
    <span aria-hidden="true">{name}</span>
  </span>;
}

function Row({ label, subtitle, evidence, kind, owner, initials, shared, onOpen, onReply }: {
  label: string; subtitle?: string; evidence?: DashboardEvidence[]; kind: keyof typeof workDashboardKindIcons;
  owner?: string; initials?: string; shared?: boolean; onOpen: () => void; onReply?: () => void;
}) {
  return <div className={`wd-list-line${onReply ? " wd-inline-reply" : ""}`}>
    <button type="button" className="wd-item-button" onClick={onReply || onOpen}>
      <WorkIcon kind={kind} />
      <span className="wd-item-main"><strong>{label}</strong>{subtitle && <small>{subtitle}</small>}
        {evidence?.map(item => <small className="wd-row-evidence" key={item.tone}>
          <b data-tone={item.tone}>{item.label}</b>{item.detail && ` · ${item.detail}`}
        </small>)}
      </span>
      {owner && <Person name={owner} initials={initials} shared={shared} />}
      {!onReply && <WorkDashboardIcon name="right" className="wd-chevron" />}
    </button>
    {onReply && <button type="button" className="wd-row-details" aria-label={`View details for ${label}`} onClick={onOpen}>
      <WorkDashboardIcon name="right" className="wd-chevron" />
    </button>}
  </div>;
}

function Pane({ title, kind, children, detail, id }: { title: string; kind: keyof typeof workDashboardKindIcons; children: ReactNode; detail?: string; id: string }) {
  return <section className="wd-pane" aria-labelledby={id}>
    <header className="wd-pane-head"><h2 id={id} tabIndex={-1}><WorkDashboardIcon name={workDashboardKindIcons[kind]} />{title}</h2>{detail && <p>{detail}</p>}</header>
    <div className="wd-list">{children}</div>
  </section>;
}

function Facts({ pairs }: { pairs: Array<[string, string | undefined]> }) {
  return <dl className="wd-facts">{pairs.filter(([, value]) => Boolean(value)).map(([name, value]) => <div key={name}><dt>{name}</dt><dd>{value}</dd></div>)}</dl>;
}

function WorkDialog({ eyebrow, title, kind, onClose, children, wide, entryFocus }: {
  eyebrow: string; title: string; kind: keyof typeof workDashboardKindIcons; onClose: () => void; children?: ReactNode; wide?: boolean;
  entryFocus?: RefObject<HTMLElement | null>;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const close = useRef<HTMLButtonElement>(null);
  useLayoutEffect(() => {
    const frame = dialog.current!;
    if (!frame.open) {
      if (typeof frame.showModal === "function") frame.showModal();
      else frame.setAttribute("open", "");
    }
    frame.scrollTop = 0;
    (entryFocus?.current || close.current)?.focus({ preventScroll: true });
  }, [eyebrow, title, entryFocus]);
  return <dialog ref={dialog} aria-labelledby="work-dialog-title" className={`wd-dialog${wide ? " wd-dialog-wide" : ""}`} onCancel={event => { event.preventDefault(); onClose(); }}>
    <header className="wd-dialog-head">
      <span>{eyebrow}</span><button ref={close} type="button" className="wd-button wd-icon-button" aria-label="Close" onClick={onClose}><WorkDashboardIcon name="close" /></button>
    </header>
    <div className="wd-dialog-body"><div className="wd-dialog-title"><WorkIcon kind={kind}/><h2 id="work-dialog-title">{title}</h2></div>{children}</div>
  </dialog>;
}

function QuestionContent({ question, showCaption }: { question: DashboardQuestion; showCaption: boolean }) {
  return <>
    <div className="wd-conversation-card">
      {showCaption && <strong>Alphonse’s question</strong>}
      <p className="wd-question-message">{question.message}</p>
    </div>
    {question.context && question.context.trim() !== question.message.trim() && <p>{question.context}</p>}
    {Boolean(question.choices?.length) && <ul className="wd-question-choices">{question.choices?.map((choice, index) => <li key={index}>{choice}</li>)}</ul>}
  </>;
}

function QuestionActions({ onReply, onDismiss }: { onReply: () => void; onDismiss?: () => Promise<void> }) {
  const [confirming, setConfirming] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const inFlight = useRef(false);
  const restoreOpen = useRef(false);
  const trigger = useRef<HTMLButtonElement>(null);
  const keep = useRef<HTMLButtonElement>(null);
  const errorRef = useRef<HTMLParagraphElement>(null);
  const titleId = useId();
  const descriptionId = useId();

  useLayoutEffect(() => {
    if (confirming) keep.current?.focus();
    else if (restoreOpen.current) trigger.current?.focus();
    restoreOpen.current = false;
  }, [confirming]);
  useLayoutEffect(() => { if (error) errorRef.current?.focus(); }, [error]);

  const submitDismissal = async () => {
    if (inFlight.current || !onDismiss) return;
    inFlight.current = true;
    setBusy(true);
    setError("");
    try {
      await onDismiss();
    } catch (cause) {
      setError(cause instanceof Error && cause.message ? cause.message : "Could not confirm dismissal. The question is still pending.");
    } finally {
      inFlight.current = false;
      setBusy(false);
    }
  };

  return confirming && onDismiss ? <div className="wd-question-confirmation" role="group" aria-labelledby={titleId} aria-describedby={descriptionId}>
    <h3 id={titleId}>Dismiss this question?</h3>
    <p id={descriptionId}>This removes the question from your pending requests without sending an answer.</p>
    <div className="wd-question-actions">
      <button ref={keep} type="button" className="wd-button" disabled={busy} onClick={() => {
        restoreOpen.current = true;
        setError("");
        setConfirming(false);
      }}>Keep pending</button>
      <button type="button" className="wd-button wd-dismiss-confirm" disabled={busy} onClick={() => void submitDismissal()}>
        {busy ? "Dismissing…" : "Dismiss question"}
      </button>
    </div>
    {error && <p ref={errorRef} tabIndex={-1} className="wd-question-error" role="alert">{error}</p>}
  </div> : <div className="wd-question-actions">
    <button type="button" className="wd-button wd-primary" onClick={onReply}><WorkDashboardIcon name="chat" />Reply in Conversation</button>
    {onDismiss && <button ref={trigger} type="button" className="wd-button" onClick={() => setConfirming(true)}>Dismiss question…</button>}
  </div>;
}

function agendaSourceNotice(result: AgendaResult | undefined) {
  if (!result) return undefined;
  const notes = [...(result.unavailable_sources || [])];
  if (result.truncated) notes.push("Some agenda entries are outside the returned results.");
  if (result.calendar_source_status === "connected") {
    if (result.calendar_event_status !== "complete") {
      notes.push(result.calendar_event_status === "partial" ? "Some Google Calendar events may be missing." : "Google Calendar events could not be loaded.");
    }
  } else if (result.calendar_source_status) {
    notes.push(result.calendar_source_status === "not_connected" ? "Connect Google Calendar in Settings to include appointments." : "Check Google Calendar access in Settings to include appointments.");
  }
  return notes.join(" ") || undefined;
}

function todayNote(count: number) {
  return count === 1 ? "1 item needs your input" : `${count} items need your input`;
}

export function WorkDashboard({ active, connected, actor, commitments, onOpenIntegrations, memberName, timezone, ownerRemindersEnabled, questions, questionsReady, destination, onAsk, onQuestion, onDismissQuestion, onConversation, renderScheduleManager, renderProjectManager, widgetDetail, onRefreshQuestions }: {
  active: boolean;
  connected: boolean;
  actor: string;
  memberName: string;
  timezone: string;
  ownerRemindersEnabled: boolean;
  commitments?: CommitmentReview;
  onOpenIntegrations?: (channel: string) => void;
  questions: DashboardQuestion[];
  questionsReady: boolean;
  destination?: { view: DashboardDestination; revision: number };
  onAsk: () => void;
  onQuestion: (question: DashboardQuestion) => void;
  onDismissQuestion: (question: DashboardQuestion) => Promise<void>;
  onConversation: (day?: string) => void;
  renderScheduleManager: (id: string, close: () => void, changed: () => void, review: (item: Commitment) => void, checksAvailable: boolean) => ReactNode;
  renderProjectManager: (id: string, close: () => void, changed: () => void, checksAvailable: boolean) => ReactNode;
  widgetDetail?: ReactNode;
  onRefreshQuestions: () => void;
}) {
  const today = dayInZone(timezone);
  const zoneLabel = dashboardTimezone(timezone);
  const [requestedRange, setRequestedRange] = useState<Range & { timezone: string }>();
  const todayRange = agendaRange(today, "Week");
  const range = requestedRange?.timezone === timezone ? requestedRange : todayRange;
  const showingCurrentWeek = range.start === todayRange.start;
  const [scopeId, setScope] = useState("");
  const [view, setView] = useState<DialogView>();
  const currentView = useRef<DialogView | undefined>(undefined);
  currentView.current = view;
  const dismissalRequests = useRef(new Map<string, Promise<void>>());
  const [dismissalNotice, setDismissalNotice] = useState("");
  const dismissalStatus = useRef<HTMLParagraphElement>(null);
  const seenDestination = useRef<number | undefined>(undefined);
  const dashboardRoot = useRef<HTMLDivElement>(null);
  const dashboardContent = useRef<HTMLDivElement>(null);
  const opener = useRef<DialogOpener | null>(null);
  const restoreAfterRead = useRef<{ source: DialogOpener; fallback: HTMLElement } | null>(null);
  const attentionButton = useRef<HTMLButtonElement>(null);
  const canRead = active && connected && Boolean(actor);
  const dashboard = useClientView<DashboardResponse>({
    user: actor, view: "work", scope: {},
    readLegacy: () => daemonRequest("work_dashboard", { actor_user_id: actor }),
    check: value => {
      const data = value as DashboardResponse;
      if (![data?.members, data?.projects, data?.work_items, data?.schedules, data?.events,
        data?.unavailable].every(Array.isArray) || !data.project_summaries) throw new Error("Invalid work dashboard");
      return data;
    },
  }, canRead);
  const work = dashboard.data || dashboard.failed ? { result: dashboard.data, failed: dashboard.failed } : undefined;
  const authorized = canRead && !!dashboard.data;
  const todaySource = useDashboardAgenda(actor, timezone, todayRange, authorized);
  const otherSource = useDashboardAgenda(actor, timezone, range, authorized && !showingCurrentWeek);
  const todayAgenda = todaySource.record;
  const agenda = showingCurrentWeek ? todayAgenda : otherSource.record;
  const reminders = useReminders(actor, authorized && ownerRemindersEnabled, true);
  const checksAvailable = canRead && work?.result?.project_checks_available === true;
  const scopeMember = work?.result?.members.find(member => member.user_id === scopeId);
  const memberUnavailable = authorized && !!scopeId && !scopeMember;
  const review = authorized && (!scopeId || scopeId === actor) ? commitments : undefined;
  const reviewItem = (item?: Commitment) => choose({ kind: "commitments", item });
  const recoveryFor = (task: DashboardTask) => task.scheduleId && task.ownerId === actor
    ? review?.data?.items.find(item => item.schedule_id === task.scheduleId) : undefined;
  const reminderList: DashboardReminder[] = reminders.items?.filter(row => row.channel === "desktop").map(row => ({
    id: row.id, message: row.message, due_at: row.due_at, series_id: row.series_id ?? undefined,
    state: row.state === "offered" ? "offered" : "pending", paused: row.state === "paused",
  })) ?? [];
  const pending = authorized ? questions : [];
  const scopedPending = !scopeId || scopeId === actor ? pending : [];
  const model = buildDashboard(work?.result, agenda?.result, reminderList, actor, memberName, timezone, range.start, scopeId, scopedPending);
  const todaySlots = showingCurrentWeek ? model.slots : buildDashboard(work?.result, todayAgenda?.result, reminderList, actor, memberName, timezone, todayRange.start, scopeId, scopedPending).slots;
  const openTasks = model.openTasks;
  const routines = model.tasks.filter(task => !task.closed && ["recurring", "success", "event", "ongoing"].includes(task.kind));
  const openTasksKnown = Boolean(work?.result && !work.result.unavailable.includes("work"));
  const openTasksTruncated = work?.result?.open_work_truncated ?? work?.result?.truncated;
  const projectMap = new Map(model.projects.map(project => [project.project_id, project.name]));

  useEffect(() => {
    if (!active || !destination || seenDestination.current === destination.revision) return;
    seenDestination.current = destination.revision;
    opener.current = null;
    setScope("");
    setDismissalNotice("");
    setView(destination.view);
  }, [active, destination]);
  useEffect(() => {
    if (!canRead || dashboard.paused || dashboard.failed || memberUnavailable) {
      setView(undefined);
      setDismissalNotice("");
      opener.current = null;
      restoreAfterRead.current = null;
    }
  }, [canRead, dashboard.paused, dashboard.failed, memberUnavailable]);
  useEffect(() => {
    const restore = restoreAfterRead.current;
    if (view || !restore || !agenda) return;
    restoreAfterRead.current = null;
    if (document.activeElement === restore.fallback) findOpener(dashboardRoot.current, restore.source)?.focus({ preventScroll: true });
  }, [agenda, view]);
  const onRangeChange = useCallback((start: string, end: string) => {
    setRequestedRange(previous => previous?.timezone === timezone && previous.start === start && previous.end === end ? previous : { start, end, timezone });
  }, [timezone]);

  const choose = (next: DialogView, source = document.activeElement) => {
    if (!view && source instanceof HTMLElement) {
      opener.current = { element: source, occurrence: source.dataset.workOccurrence, placement: source.dataset.agendaPlacement };
    }
    restoreAfterRead.current = null;
    setDismissalNotice("");
    setView(next);
  };
  const close = () => {
    const source = opener.current;
    setView(undefined);
    setDismissalNotice("");
    opener.current = null;
    window.requestAnimationFrame(() => {
      const target = findOpener(dashboardRoot.current, source);
      if (target) {
        target.focus({ preventScroll: true });
        return;
      }
      const fallback = (source?.occurrence && dashboardRoot.current?.querySelector<HTMLElement>(`.work-agenda-switch [aria-pressed="true"]`))
        || attentionButton.current || dashboardContent.current;
      fallback?.focus({ preventScroll: true });
      if (fallback && source?.occurrence && !agenda) restoreAfterRead.current = { source, fallback };
    });
  };
  const refresh = () => {
    dashboard.retry();
    todaySource.retry();
    otherSource.retry();
    if (ownerRemindersEnabled && (reminders.failed || reminders.legacy)) reminders.retry();
  };
  const ownerName = (id: string) => model.members.get(id) || undefined;
  const initialsFor = (id: string) => work?.result?.members.find(member => member.user_id === id)?.initials;
  const ownerLabel = (id: string) => {
    const name = ownerName(id);
    return name ? `${name} · ${id === actor ? "Only you" : "Shared with you"}` : undefined;
  };
  const questionsFor = (task: DashboardTask) => task.questionTaskId ? scopedPending.filter(question => question.taskId === task.questionTaskId) : [];
  const taskFor = (question: DashboardQuestion) => model.tasks.find(task => task.questionTaskId && task.questionTaskId === question.taskId);
  const questionLabel = (question: DashboardQuestion) => taskFor(question)?.name?.trim() || question.title?.trim() || "";
  const questionTitle = (question: DashboardQuestion) => questionPreview(questionLabel(question) || question.message, 85);
  const questionDetailTitle = (question: DashboardQuestion, taskName = questionLabel(question)) =>
    taskName && taskName.trim() !== question.message.trim() ? questionPreview(taskName, 85) : genericQuestionTitle;
  const questionActions = (question: DashboardQuestion) => <QuestionActions key={question.id} onReply={() => replyTo(question)}
    onDismiss={question.canDismiss === true ? async () => {
      const source = view;
      let request = dismissalRequests.current.get(question.id);
      if (!request) {
        request = onDismissQuestion(question);
        dismissalRequests.current.set(question.id, request);
      }
      try {
        await request;
      } finally {
        if (dismissalRequests.current.get(question.id) === request) dismissalRequests.current.delete(question.id);
      }
      if (currentView.current === source) {
        setDismissalNotice("Question dismissed.");
        setView({ kind: "attention" });
      }
    } : undefined} />;
  const taskRow = (task: DashboardTask) => {
    const linked = questionsFor(task);
    const reply = linked.length === 1 ? () => replyTo(linked[0], task) : undefined;
    const active = task.status === "In progress" || todaySlots.some(slot =>
      slot.day === today && slot.task.id === task.id && slot.status === "In progress");
    const evidence: DashboardEvidence[] = [];
    if (linked.length) evidence.push({ tone: "blocked", label: linked.length === 1 ? "Needs your reply" : todayNote(linked.length) });
    else if (task.expiredQuestionAt) evidence.push({ tone: "expired", label: "Question expired" });
    else if (!task.closed && task.blockedCriterion) evidence.push({ tone: "blocked", label: "Blocked", detail: questionPreview(task.blockedCriterion, 100) });
    else if (active) evidence.push({ tone: "active", label: "In progress" });
    const timing = task.latest || (task.scheduleId && !task.message ? task.timing : undefined);
    const recovery = recoveryFor(task);
    const subtitle = recovery ? "Schedule · " + scheduleReviewStatus(recovery) : [workKindLabel[task.kind], linked.length || task.expiredQuestionAt || active ? undefined : task.status, timing].filter(Boolean).join(" · ");
    return <Row key={task.id} label={task.name} subtitle={subtitle} evidence={evidence} kind={task.kind}
      owner={ownerName(task.ownerId)} initials={initialsFor(task.ownerId)} shared={task.ownerId !== actor}
      onOpen={() => choose({ kind: "task", id: task.id })} onReply={reply} />;
  };

  function replyTo(question: DashboardQuestion, task = taskFor(question)) {
    const project = projectMap.get(question.projectId || task?.projectId || "");
    onQuestion({ ...question, title: project || task?.name || question.title });
  }

  function taskDetail(task: DashboardTask, occurrence?: DashboardSlot) {
    const linked = questionsFor(task);
    const question = occurrence
      ? linked.find(item => item.id === occurrence.questionId)
      : linked.length === 1 ? linked[0] : undefined;
    const title = question ? questionDetailTitle(question, task.name) : task.name;
    const recovery = recoveryFor(task);
    const status = recovery ? scheduleReviewStatus(recovery) : occurrence?.status || (linked.length ? "Needs your reply" : task.expiredQuestionAt ? "Question expired" : task.status);
    const occurrenceLabel = occurrence?.relation.startsWith("To ") ? "Appointment" : occurrence?.relation;
    const occurrenceTime = occurrence ? `${formatDashboardDay(occurrence.day)} · ${occurrence.timing}` : undefined;
    const trigger = task.trigger && occurrence
      ? occurrenceLabel === "Actual execution" ? "Scheduled time unavailable for this run" : occurrenceTime
      : task.trigger;
    return <WorkDialog eyebrow={workKindLabel[task.kind]} title={title} kind={task.kind} onClose={close}>
      {task.description && task.description.trim() !== question?.message.trim() && <p>{task.description}</p>}
      <Facts pairs={[
        ["For", ownerLabel(task.ownerId)], ["Status", status],
        [occurrenceLabel || "Timing", occurrenceTime || (recovery ? undefined : task.timing)],
        ["Project", projectMap.get(task.projectId || "")], ["Trigger", trigger], ["Delivery", task.delivery],
        ["Source", task.source], ["Latest verified activity", task.latest],
      ]} />
      {task.message && <div className="wd-conversation-card"><strong>Reminder message</strong><p>“{task.message}”</p></div>}
      {question && <QuestionContent question={question} showCaption={title !== genericQuestionTitle} />}
      {!occurrence && linked.length > 1 && <div className="wd-dialog-list">{linked.map(item =>
        <Row key={item.id} kind="attention" label={questionPreview(item.message, 135)} onOpen={() => choose({ kind: "question", id: item.id })} />)}</div>}
      {status === "Planned" && occurrence && <p>Expected timing. This occurrence hasn’t been recorded as run.</p>}
      {status === "No run recorded" && <p>No execution is recorded for this occurrence.</p>}
      {question ? questionActions(question)
        : task.conversationDay && <button type="button" className="wd-button" onClick={() => onConversation(task.conversationDay || undefined)}><WorkDashboardIcon name="chat" />Open in Conversation</button>}
      {recovery && <button type="button" className="wd-button" onClick={() => reviewItem(recovery)}>Review this schedule</button>}
      {task.scheduleId && task.ownerId === actor && <button type="button" className="wd-text-button" onClick={() => choose({ kind: "manage-schedules", id: task.scheduleId! })}>Schedule details and history</button>}
    </WorkDialog>;
  }

  function renderDialog() {
    if (!view || !authorized) return null;
    if (view.kind === "commitments") return <WorkDialog eyebrow="Only you" title="Commitment review" kind="ongoing" onClose={close}>
      {review ? <CommitmentPanel key={review.scope} review={review} initial={view.item} onChanged={refresh}
        onOpenIntegrations={onOpenIntegrations && (channel => { close(); onOpenIntegrations(channel); })} />
        : <p role="status">Reconnect as the owner to review your commitments.</p>}
    </WorkDialog>;
    if (view.kind === "attention") return <WorkDialog eyebrow="Input requests" title="Needs your input" kind="attention" onClose={close} entryFocus={dismissalNotice ? dismissalStatus : undefined}>
      {dismissalNotice && <p ref={dismissalStatus} tabIndex={-1} className="wd-question-success" role="status">{dismissalNotice}</p>}
      {!questionsReady && <p role="status">Some input requests could not be checked yet. <button type="button" className="wd-text-button" onClick={onRefreshQuestions}>Check again</button></p>}
      {pending.length ? <><p>Choose a request to see what Alphonse needs to continue.</p><div className="wd-dialog-list">{pending.map(question => {
        const label = questionLabel(question);
        return <Row key={question.id} kind="attention" label={questionTitle(question)}
          subtitle={label && label !== question.message.trim() ? questionPreview(question.message, 135) : undefined}
          onOpen={() => choose({ kind: "question", id: question.id })} />;
      })}</div></>
        : questionsReady && <p>No requests are waiting for your reply.</p>}
    </WorkDialog>;
    if (view.kind === "tasks") return <WorkDialog eyebrow="Alphonse’s work" title="Open tasks" kind="work" onClose={close}>
      {openTasks.length ? <div className="wd-dialog-list">{openTasks.map(taskRow)}</div>
        : <p>{openTasksKnown && !openTasksTruncated ? "No open tasks in this view." : "Open tasks could not be checked yet."}</p>}
      {openTasksTruncated && <p>Some open tasks may be outside the returned results.</p>}
      <button type="button" className="wd-text-button" onClick={() => choose({ kind: "manage-project", id: "" })}>Work history and project management</button>
    </WorkDialog>;
    if (view.kind === "question") {
      const question = pending.find(item => item.id === view.id);
      const linked = question && taskFor(question);
      const title = question ? questionDetailTitle(question) : "Request updated";
      return <WorkDialog eyebrow="Input request" title={title} kind="attention" onClose={close}>
        {question ? <>
          {linked?.projectId && <p>{projectMap.get(linked.projectId)}</p>}
          <QuestionContent question={question} showCaption={title !== genericQuestionTitle} />
          {questionActions(question)}
        </> : <p>This request is no longer in your list.</p>}
      </WorkDialog>;
    }
    if (view.kind === "project") {
      const project = model.projects.find(item => item.project_id === view.id);
      const items = model.tasks.filter(task => task.projectId === view.id);
      if (project) return <WorkDialog eyebrow="Project outcome" title={project.name} kind="outcome" onClose={close}>
        {project.description && <p>{project.description}</p>}
        <Facts pairs={[["For", ownerLabel(project.owner_user_id)], ["Visible progress", progress(project.project_id, items)]]} />
        <h3>Tasks Alphonse is tracking</h3>
        {items.length ? <div className="wd-dialog-list">{items.map(taskRow)}</div> : <p>No tasks in this view.</p>}
        {project.owner_user_id === actor && <button type="button" className="wd-text-button" onClick={() => choose({ kind: "manage-project", id: project.project_id })}>Project activity and settings</button>}
      </WorkDialog>;
    }
    if (view.kind === "manage-schedules") return <WorkDialog eyebrow="Schedule details" title="Manage schedules" kind="recurring" wide onClose={close}>
      {renderScheduleManager(view.id, close, refresh, reviewItem, checksAvailable)}
    </WorkDialog>;
    if (view.kind === "manage-project") return <WorkDialog eyebrow="Alphonse’s work" title="Projects and work history" kind="outcome" wide onClose={close}>
      {renderProjectManager(view.id, close, refresh, checksAvailable)}
    </WorkDialog>;
    if (view.kind === "task" || view.kind === "schedule") {
      const id = view.id;
      const item = model.tasks.find(task => task.id === id || task.scheduleId === id || task.questionTaskId === id);
      if (item) return taskDetail(item);
      if (view.kind === "schedule" && work?.result) return <WorkDialog eyebrow="Schedule details" title="Manage schedules" kind="recurring" wide onClose={close}>
        {renderScheduleManager(id, close, refresh, reviewItem, checksAvailable)}
      </WorkDialog>;
    }
    if (view.kind === "occurrence") {
      const selected = model.slots.find(item => item.id === view.occurrence.id);
      if (selected) return taskDetail(selected.task, selected);
    }
    return <WorkDialog eyebrow="Alphonse’s work" title="Work details" kind="work" onClose={close}>
      <p role="status">{canRead && !work ? "Loading work…" : "This item is unavailable in the current view."}</p>
    </WorkDialog>;
  }

  function progress(projectId: string, items: DashboardTask[]) {
    const totals = !scopeId ? work?.result?.project_summaries[projectId] : undefined;
    const completed = totals?.completed ?? items.filter(task => task.status === "Done").length;
    const total = totals?.total ?? items.filter(task => task.status !== "Cancelled").length;
    return `${completed} of ${total} visible tasks done`;
  }

  const attentionCount = scopedPending.length;
  const notice = `${attentionCount} ${attentionCount === 1 ? "needs" : "need"} you`;
  const showAttention = attentionCount > 0;
  const openAttention = (source: HTMLButtonElement) => attentionCount === 1 ? replyTo(scopedPending[0]) : choose({ kind: "attention" }, source);
  const memberAgendaAvailable = (result: AgendaResult | undefined) => !scopeId || scopeId === actor || Boolean(result?.owner_scope?.includes(scopeId));
  const unavailableForMember = Boolean(agenda?.result) && !memberAgendaAvailable(agenda?.result);
  const agendaNotice = agenda?.failed ? "Agenda could not be loaded." : !connected ? "Reconnect to check the agenda."
    : unavailableForMember ? "Agenda entries are unavailable for this member." : agendaSourceNotice(agenda?.result);
  const waitingForReminders = ownerRemindersEnabled && !reminders.items && !reminders.failed;
  const agendaKnown = !!todayAgenda?.result && !todayAgenda.pending && !todayAgenda.incomplete &&
    memberAgendaAvailable(todayAgenda.result) && (!ownerRemindersEnabled || !!reminders.items);
  const workKnown = Boolean(work?.result);
  const hasWorkError = Boolean(work?.failed || reminders?.failed || work?.result?.unavailable.length);

  if (!connected || dashboard.paused || dashboard.failed) return <div className="work-dashboard" aria-label="Alphonse’s work">
    <p className="wd-source-note" role="status">{!connected ? "Reconnect to check work." :
      dashboard.paused ? "Return to this window to view work." : <>Work could not be loaded. <button type="button" className="wd-text-button" onClick={dashboard.retry}>Retry</button></>}</p>
  </div>;

  return <div ref={dashboardRoot} className="work-dashboard" aria-label="Alphonse’s work">
    <a className="wd-skip" href="#work-dashboard-content">Skip to Alphonse’s work</a>
    <header className="wd-topbar">
      <div className="wd-breadcrumb"><span>Workspace</span><WorkDashboardIcon name="right" /><strong>Alphonse’s work</strong></div>
      <div className="wd-top-actions">
        <label className="wd-scope"><WorkDashboardIcon name="users" /><span className="wd-sr-only">Whose work to show</span>
          <select value={scopeId} onChange={event => setScope(event.target.value)}>
            <option value="">Visible work</option>
            {scopeId && !scopeMember && <option value={scopeId}>Selected member</option>}
            {work?.result?.members.map(member => <option key={member.user_id} value={member.user_id}>For {member.display_name}{member.user_id === actor ? "" : " · shared"}</option>)}
          </select>
        </label>
        {showAttention && <button ref={attentionButton} type="button" className="wd-button wd-notice" aria-label={notice} onClick={event => {
          const onlyQuestion = scopedPending.length === 1 ? scopedPending[0] : undefined;
          // A standalone owner question has no row with a details and dismissal action.
          if (onlyQuestion?.kind === "owner") choose({ kind: "question", id: onlyQuestion.id }, event.currentTarget);
          else openAttention(event.currentTarget);
        }}>
          <span key={attentionCount} className="wd-attention-dot" aria-hidden="true" /><span>{notice}</span>
        </button>}
      </div>
    </header>
    {memberUnavailable ? <p className="wd-source-note" id="work-dashboard-content" role="status" tabIndex={-1}>
      This member’s work is unavailable. Choose another view from the menu above.
    </p> : <>
    <div ref={dashboardContent} className="wd-stage" id="work-dashboard-content" tabIndex={-1}>
      <header className="wd-titlebar">
        <div><p className="wd-dateline"><WorkDashboardIcon name="calendar" />{formatDashboardDay(today, true)}</p>
          <h1>Alphonse’s work</h1><p className="wd-subtitle">See what’s next and where I need your help.</p></div>
        <button type="button" className="wd-button wd-primary" onClick={onAsk}><WorkDashboardIcon name="chat" />Ask Alphonse</button>
      </header>
      <section className="wd-summary" aria-label="Work overview">
        <div className="wd-summary-cell"><strong>{agendaKnown ? todaySlots.filter(slot => slot.day === today).length : "—"}</strong><span>On today’s agenda<small>Tasks and appointments</small></span></div>
        <button type="button" className="wd-summary-cell wd-summary-link" onClick={() => dashboardRoot.current?.querySelector<HTMLElement>("#wd-projects")?.focus()}><strong>{workKnown ? model.projects.length : "—"}</strong><span>Active projects<small>View the project list</small></span><WorkDashboardIcon name="arrow" /></button>
        <button type="button" className="wd-summary-cell wd-summary-link" onClick={() => choose({ kind: "tasks" })}><strong>{openTasksKnown && (!openTasksTruncated || openTasks.length) ? `${openTasks.length}${openTasksTruncated ? "+" : ""}` : "—"}</strong><span>Open tasks<small>View delegated work</small></span><WorkDashboardIcon name="arrow" /></button>
      </section>
      {review && <CommitmentBanner review={review} open={() => reviewItem()} />}
      {showAttention && <section className="wd-attention" aria-label="Needs your attention">
        <span className="wd-prompt-mark"><WorkDashboardIcon name="help" /></span>
        <div className="wd-focus-content">
          <strong>{todayNote(attentionCount)}</strong>
          <span>{questionTitle(scopedPending[0])}{attentionCount > 1 && ` and ${attentionCount - 1} more`}</span>
        </div>
        {attentionCount === 1 && scopedPending[0].canDismiss && <button type="button" className="wd-button"
          onClick={event => choose({ kind: "question", id: scopedPending[0].id }, event.currentTarget)}>Review or dismiss</button>}
        <button type="button" className="wd-button" onClick={event => openAttention(event.currentTarget)}><WorkDashboardIcon name="arrow" />
          {attentionCount === 1 ? "Reply in Conversation" : "Review requests"}
        </button>
      </section>}
      {connected && !questionsReady && !showAttention && <p className="wd-source-note" role="status">
        Input requests could not be checked yet. <button type="button" className="wd-text-button" onClick={onRefreshQuestions}>Check again</button>
      </p>}
      {hasWorkError && <p className="wd-source-note" role="status">Some work could not be loaded. <button type="button" className="wd-text-button" onClick={refresh}>Retry</button></p>}
      {work?.result?.truncated && <p className="wd-source-note" role="status">Some work is outside the returned results.</p>}
      {authorized && widgetDetail}
      <div className="wd-layout">
        <WorkDashboardAgenda key={timezone} today={today} timezoneLabel={zoneLabel} items={model.slots} onRangeChange={onRangeChange}
          loading={canRead && (!agenda || agenda.pending || waitingForReminders)}
          unavailable={!connected || agenda?.failed || agenda?.incomplete || reminders.failed || unavailableForMember}
          notice={agendaNotice} onRetry={agenda?.failed || agenda?.calendarFailed ? refresh : undefined}
          onSelect={(occurrence: DashboardOccurrence, row) => {
            const selected = model.slots.find(item => item.id === occurrence.id);
            if (!selected) return;
            const question = scopedPending.find(item => item.id === selected.questionId);
            if (question) replyTo(question, selected.task);
            else choose({ kind: "occurrence", occurrence: selected }, row);
          }} />
        <aside className="wd-stack" aria-label="Projects and continuing work">
          <Pane title="Projects" kind="outcome" id="wd-projects">
            {model.projects.length ? model.projects.map(project => {
              const items = model.tasks.filter(task => task.projectId === project.project_id);
              const linked = scopedPending.filter(question => question.projectId === project.project_id || (question.taskId && items.some(task => task.questionTaskId === question.taskId)));
              const activeTask = items.find(task => task.status === "In progress") ||
                todaySlots.find(slot => slot.day === today && slot.task.projectId === project.project_id && slot.status === "In progress")?.task;
              const blockedTask = items.find(task => !task.closed && task.blockedCriterion);
              const expiredTask = items.find(task => task.expiredQuestionAt && todaySlots.some(slot =>
                slot.task.id === task.id && slot.status === "Question expired"));
              const evidence: DashboardEvidence[] = [];
              if (linked.length) evidence.push({ tone: "blocked", label: linked.length === 1 ? "Needs your reply" : todayNote(linked.length), detail: questionTitle(linked[0]) });
              else if (blockedTask) evidence.push({ tone: "blocked", label: "Blocked", detail: questionPreview(blockedTask.name, 85) });
              else if (activeTask) evidence.push({ tone: "active", label: "In progress", detail: questionPreview(activeTask.name, 85) });
              if (expiredTask) evidence.push({ tone: "expired", label: "Question expired", detail: questionPreview(expiredTask.name, 85) });
              return <Row key={project.project_id} label={project.name} subtitle={progress(project.project_id, items)} evidence={evidence}
                kind="outcome" owner={ownerName(project.owner_user_id)} initials={initialsFor(project.owner_user_id)} shared={project.owner_user_id !== actor}
                onReply={linked.length === 1 ? () => replyTo(linked[0]) : undefined} onOpen={() => choose({ kind: "project", id: project.project_id })} />;
            }) : <p className="wd-empty">{workKnown ? "No projects in this view." : canRead && !work ? "Loading projects…" : "Projects unavailable."}</p>}
          </Pane>
          <Pane title="Routines & triggers" kind="recurring" id="wd-routines" detail="Work I keep doing in the background.">
            {routines.length ? routines.map(taskRow) : <p className="wd-empty">{workKnown ? "No routines or triggers in this view." : canRead && !work ? "Loading routines…" : "Routines unavailable."}</p>}
          </Pane>
        </aside>
      </div>
    </div>
    {renderDialog()}
    </>}
  </div>;
}
