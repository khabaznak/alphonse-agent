import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { useClientView } from "./clientView";
import { daemonRequest } from "./api";
import { workStatus } from "./WorkOverview";

type Plan = { scheduled_task_id: string; name: string; status: string; next_run_at: string | null };
export type HouseholdOverview = {
  member: { user_id: string; display_name: string }; day: string; timezone: string; generated_at: string;
  projects: Array<{ project_id: string; name: string; status: string }>;
  plans: Plan[]; routines: Plan[];
  tasks: Array<{ task_id: string; goal: string; status: string; conversation_day: string }>;
  questions: Array<{ question_id: string; message: string }>;
  unavailable: string[]; bounded: string[];
};

// Validate both request identity and response audience before rendering any records.
export function currentHousehold(data: HouseholdOverview | null, user: string, personal: boolean, key: string): HouseholdOverview | null {
  return data?.member.user_id === user && key === `${user}:${personal}` ? data : null;
}

type Props = {
  user: string; active: boolean; connected: boolean; isAdmin: boolean;
  onProject: (id: string) => void; onAgenda: (id: string) => void;
  onConversation: (day: string) => void; onQuestions: () => void; onMembers: () => void;
};

export function HouseholdWorkspace({ user, active, connected, isAdmin, onProject, onAgenda, onConversation, onQuestions, onMembers }: Props) {
  const [personal, setPersonal] = useState(false);
  const generation = useRef(0);
  const scope = { include_personal: personal };
  const view = useClientView<HouseholdOverview>({
    user, view: "household", scope,
    readLegacy: () => daemonRequest("household_overview", { actor_user_id: user, ...scope }),
    check: value => {
      const data = value as HouseholdOverview;
      if (data?.member?.user_id !== user || ![data.projects, data.plans, data.routines, data.questions, data.tasks,
        data.unavailable, data.bounded].every(Array.isArray)
        || (!personal && (data.plans.length || data.routines.length || data.questions.length || data.tasks.length))) {
        throw new Error("Household audience mismatch");
      }
      return data;
    },
  }, active && connected);
  const { data, failed: error, refreshing: loading, retry: load } = view;
  useLayoutEffect(() => () => { ++generation.current; }, [user, personal, active, connected, view.generation, view.paused]);
  useEffect(() => { if (!active) setPersonal(false); }, [active]);
  const open = async (kind: "projects" | "plans" | "routines" | "tasks" | "questions", id: string) => {
    if (loading) return;
    const version = ++generation.current;
    // The shared watch is not authorization to navigate. Require a new
    // read after the click, then check membership and pending status.
    const fresh = await view.refresh();
    if (!fresh || version !== generation.current) return;
    if (kind === "projects" && fresh.projects.some(p => p.project_id === id)) onProject(id);
    else if ((kind === "plans" || kind === "routines") && fresh[kind].some(p => p.scheduled_task_id === id)) onAgenda(id);
    else if (kind === "tasks") { const task = fresh.tasks.find(t => t.task_id === id); if (task) onConversation(task.conversation_day); }
    else if (kind === "questions" && fresh.questions.some(q => q.question_id === id)) onQuestions();
  };
  const plan = (item: Plan, kind: "plans" | "routines") => <li key={item.scheduled_task_id}><div><strong>{item.name}</strong><small>Only you · {item.next_run_at ? new Date(item.next_run_at).toLocaleString(undefined, { timeZone: data?.timezone }) : "No next run recorded"}</small></div><button aria-disabled={loading} onClick={() => void open(kind, item.scheduled_task_id)}>Open in Agenda</button></li>;
  return <div className="household-workspace">
    <header className="household-intro"><p className="eyebrow">A shared everyday life</p><h1>Home, in the picture.</h1><p>Plans, routines, and things that need a hand.</p><p>{data && <>Current member: <strong>{data.member.display_name}</strong> · </>}{personal ? "Only you: your records alongside shared efforts" : "Shared: efforts you own or belong to"}</p>
      <div className="household-actions" role="group" aria-label="Household audience"><button aria-pressed={!personal} onClick={() => setPersonal(false)}>Shared</button><button aria-pressed={personal} onClick={() => setPersonal(true)}>Only you</button><button disabled={!connected || view.paused} aria-disabled={loading} onClick={() => void load()}>Refresh</button>{isAdmin && <button onClick={onMembers}>Manage members</button>}</div>
    </header>
    {!connected ? <p role="status">Household is unavailable while disconnected. Reconnect to refresh.</p> : view.paused ? <p role="status">Return to this window to view Household.</p> : error ? <div role="alert"><p>Household could not be refreshed. Previous cards have been cleared.</p><button onClick={() => void load()}>Retry</button></div> : !data ? <p role="status">Refreshing household…</p> : <>
      {!!data.unavailable.length && <p role="alert">Some sources are unavailable: {data.unavailable.join(", ")}. Their cards have been cleared. <button onClick={() => void load()}>Retry sources</button></p>}
      <div className="household-grid">
        <section className="card household-wide"><header><h2>Today at home</h2><span>{data.day} · {data.timezone}</span></header>{personal ? <>{data.plans.length ? <ul>{data.plans.map(item => plan(item, "plans"))}</ul> : <p>{data.unavailable.includes("schedules") ? "Today's plans are unavailable." : "No plans due today in your available schedules."}</p>}<button onClick={() => onAgenda("")}>View your Agenda</button></> : <p>Schedules are personal under the current sharing rules. Choose “Only you” to see your plans and routines.</p>}</section>
        <section className="card household-wide"><header><h2>Shared efforts</h2><span>Shared with project members</span></header>{data.projects.length ? <ul className="household-efforts">{data.projects.map(p => <li key={p.project_id}><div><strong>{p.name}</strong><small>Shared · {workStatus(p.status)}</small></div><button aria-disabled={loading} onClick={() => void open("projects", p.project_id)}>See the plan</button></li>)}</ul> : <p>{data.unavailable.includes("projects") ? "Shared efforts are unavailable." : "No active shared efforts for this member. Plan something together in conversation."}</p>}</section>
        {personal && <>
          <section className="card"><header><h2>Needs your input</h2><span>Only you</span></header>{data.questions.length ? <ul>{data.questions.map(q => <li key={q.question_id}><div><strong>{q.message}</strong><small>Your answer is requested</small></div><button aria-disabled={loading} onClick={() => void open("questions", q.question_id)}>Open question</button></li>)}</ul> : <p>{data.unavailable.includes("questions") ? "Questions are unavailable." : "No pending questions for you."}</p>}</section>
          <section className="card"><header><h2>Your routines</h2><span>Only you</span></header>{data.routines.length ? <ul>{data.routines.map(item => plan(item, "routines"))}</ul> : <p>{data.unavailable.includes("schedules") ? "Routines are unavailable." : "No active repeating schedules in this view."}</p>}</section>
          <section className="card household-wide"><header><h2>Small things, in progress</h2><span>Only you · Alphonse executes</span></header>{data.tasks.length ? <ul>{data.tasks.map(t => <li key={t.task_id}><div><strong>{t.goal}</strong><small>{workStatus(t.status)}</small></div><button aria-disabled={loading} onClick={() => void open("tasks", t.task_id)}>Related conversation</button></li>)}</ul> : <p>{data.unavailable.includes("tasks") ? "Tasks are unavailable." : "No active tasks in this view. Delegate everyday work in conversation."}</p>}</section>
        </>}
      </div>
      <p className="household-footnote">{personal ? "Up to 12 cards per section, from the first 100 active schedules and 50 active tasks. Open Agenda or Projects & Tasks for more. " : "Up to 12 active shared projects. "}Refreshed {new Date(data.generated_at).toLocaleTimeString()}. {data.bounded.length > 0 && "More available records may be found in the related workspace."}</p>
    </>}
  </div>;
}
