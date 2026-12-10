import { useEffect, useId, useMemo, useState } from "react";
import { agendaRange, shiftDay } from "./agendaDates";
import { WorkDashboardIcon, workDashboardKindIcons } from "./WorkDashboardIcon";
import "./work-dashboard-agenda.css";

export type DashboardOccurrence = {
  id: string;
  day: string;
  time: string;
  order: number;
  relation: string;
  title: string;
  shortTitle?: string;
  detail?: string;
  owner?: { name: string; initials?: string; variant?: "primary" | "shared" };
  kind: "appointment" | "recurring" | "success" | "dated" | "event" | "ongoing" | "adhoc";
  status: string;
  statusTone?: "done" | "waiting" | "appointment" | "active" | "expired";
};

type Props = {
  today: string;
  timezoneLabel: string;
  items: DashboardOccurrence[];
  onRangeChange?: (startDate: string, endDate: string) => void;
  onSelect: (occurrence: DashboardOccurrence, opener: HTMLButtonElement) => void;
  loading?: boolean;
  unavailable?: boolean;
  notice?: string;
  onRetry?: () => void;
};

const shortDate = new Intl.DateTimeFormat("en-US", { month: "short", day: "numeric", timeZone: "UTC" });
const fullDate = new Intl.DateTimeFormat("en-US", { weekday: "long", month: "short", day: "numeric", timeZone: "UTC" });
const weekday = new Intl.DateTimeFormat("en-US", { weekday: "short", timeZone: "UTC" });
const civilDate = (day: string) => new Date(`${day}T12:00:00Z`);
const itemCount = (count: number) => `${count} ${count === 1 ? "item" : "items"}`;

function DayButton({ day, today, selected, count, compact, onChoose }: {
  day: string;
  today: string;
  selected: string;
  count: number | undefined;
  compact?: boolean;
  onChoose: (day: string) => void;
}) {
  const date = civilDate(day);
  const label = fullDate.format(date);
  return <button type="button" className="work-agenda-day" onClick={() => onChoose(day)}
    aria-label={count === undefined ? label : `${label}, ${itemCount(count)}`}
    aria-current={day === today ? "date" : undefined} aria-pressed={day === selected}>
    <span>{weekday.format(date)}</span><strong>{date.getUTCDate()}</strong>
    {compact ? count !== undefined && <small>{itemCount(count)}</small>
      : <span className="work-agenda-day-dot" data-present={Boolean(count)} aria-hidden="true" />}
  </button>;
}

function AgendaOwner({ owner }: { owner: NonNullable<DashboardOccurrence["owner"]> }) {
  const initials = owner.initials ?? owner.name.split(/\s+/).slice(0, 2).map(part => part[0]).join("");
  return <span className="work-agenda-owner">
    <span className="work-agenda-avatar" data-owner-variant={owner.variant} aria-hidden="true">{initials}</span>
    <span>{owner.name}</span>
  </span>;
}

function AgendaTimeline({ id, day, today, timezoneLabel, items, onSelect, headingId, unknown }: {
  id: string;
  day: string;
  today: string;
  timezoneLabel?: string;
  items: DashboardOccurrence[];
  onSelect: Props["onSelect"];
  headingId?: string;
  unknown: boolean;
}) {
  return <>
    <div className="work-agenda-day-heading" id={headingId} tabIndex={headingId ? -1 : undefined}>
      <h3 id={id}>{fullDate.format(civilDate(day))}{day === today && " · Today"}</h3>
      {!unknown && <span>{itemCount(items.length)}{timezoneLabel && ` · ${timezoneLabel}`}</span>}
    </div>
    {items.length > 0
      ? <div className="work-agenda-timeline">{items.map(item => {
        const ownerLabel = item.owner ? `, for ${item.owner.name}` : "";
        return <div className="work-agenda-time-row" key={item.id}>
          <div className="work-agenda-time-anchor"><strong>{item.time}</strong>{item.relation && <span>{item.relation}</span>}</div>
          <button type="button" className="work-agenda-row" data-kind={item.kind} data-work-occurrence={item.id}
            data-agenda-placement={headingId ? "compact" : "timeline"} onClick={event => onSelect(item, event.currentTarget)}
            aria-label={`${item.title}, ${item.time}${ownerLabel}, ${item.status}`}>
            <span className="work-agenda-item-icon"><WorkDashboardIcon name={workDashboardKindIcons[item.kind]} /></span>
            <span className="work-agenda-item-title"><strong>{item.title}</strong>{item.detail && <small>{item.detail}</small>}</span>
            {item.owner && <AgendaOwner owner={item.owner} />}
            <span className="work-agenda-badge" data-tone={item.statusTone}>{item.status}</span>
          </button>
        </div>;
      })}</div>
      : !unknown && !headingId && <p className="work-agenda-empty">Nothing is on the agenda for this day.</p>}
  </>;
}

/** The daily and weekly views share one date, one range query, and a common occurrence detail callback. */
export function WorkDashboardAgenda({ today, timezoneLabel, items, onRangeChange, onSelect, loading, unavailable, notice, onRetry }: Props) {
  const headingId = useId();
  const [view, setView] = useState<"Today" | "Week">("Today");
  const [chosenDate, setChosenDate] = useState<string>();
  const day = chosenDate ?? today;
  const range = agendaRange(day, "Week");
  const { start, end, days } = range;
  const itemsByDay = useMemo(() => {
    const grouped = new Map<string, DashboardOccurrence[]>();
    for (const item of items) {
      let entries = grouped.get(item.day);
      if (!entries) grouped.set(item.day, entries = []);
      entries.push(item);
    }
    for (const entries of grouped.values()) entries.sort((a, b) => a.order - b.order);
    return grouped;
  }, [items]);
  const entriesFor = (date: string) => itemsByDay.get(date) ?? [];
  const unknown = Boolean(loading || unavailable);
  const countFor = (date: string) => unknown ? undefined : entriesFor(date).length;
  const setDate = (date: string) => setChosenDate(date === today ? undefined : date);
  const compactHeading = (date: string) => `${headingId}-day-${date}`;
  const timeline = (date: string, compact = false) => <AgendaTimeline id={`${headingId}-${compact ? "compact" : "selected"}-${date}`}
    today={today} day={date} timezoneLabel={compact ? undefined : timezoneLabel} unknown={unknown}
    items={entriesFor(date)} onSelect={onSelect} headingId={compact ? compactHeading(date) : undefined} />;
  const jumpToDate = (date: string) => {
    setDate(date);
    const heading = document.getElementById(compactHeading(date));
    heading?.focus({ preventScroll: true });
    heading?.scrollIntoView?.({ block: "start" });
  };
  useEffect(() => { onRangeChange?.(start, end); }, [start, end, onRangeChange]);

  return <section className="work-dashboard-agenda" aria-labelledby={headingId}>
    <header className="work-agenda-heading">
      <h2 id={headingId}><WorkDashboardIcon name="calendar" />Agenda</h2>
      <div className="work-agenda-switch" role="group" aria-label="Agenda view">
        <button type="button" aria-pressed={view === "Today"} onClick={() => setView("Today")}>Today</button>
        <button type="button" aria-pressed={view === "Week"} onClick={() => setView("Week")}>Week</button>
      </div>
    </header>
    <div className="work-agenda-toolbar">
      <div className="work-agenda-range">
        <strong>{shortDate.format(civilDate(start))} – {shortDate.format(civilDate(days[6]))}</strong>
        {view === "Week" && !unknown && <small>{itemCount(days.reduce((total, date) => total + entriesFor(date).length, 0))} · {timezoneLabel}</small>}
      </div>
      <div className="work-agenda-date-controls" role="group" aria-label="Date navigation">
        <button type="button" aria-label="Previous week" title="Previous week" onClick={() => setDate(shiftDay(day, -7))}><WorkDashboardIcon name="left" /></button>
        <button type="button" onClick={() => setChosenDate(undefined)}>{view === "Week" ? "This week" : "Back to today"}</button>
        <button type="button" aria-label="Next week" title="Next week" onClick={() => setDate(shiftDay(day, 7))}><WorkDashboardIcon name="right" /></button>
      </div>
    </div>
    {loading && <p className="work-agenda-notice" role="status">Loading agenda…</p>}
    {notice && <div className="work-agenda-notice" role="status"><p>{notice}</p>{onRetry && <button type="button" onClick={onRetry}>Retry agenda</button>}</div>}
    {view === "Today" ? <>
      <div className="work-agenda-day-strip" role="group" aria-label="Choose a date">
        {days.map(date => <DayButton key={date} day={date} today={today} selected={day} count={countFor(date)} onChoose={setDate} />)}
      </div>
      {timeline(day)}
    </> : <>
      <div className="work-agenda-week-desktop">
        <div className="work-agenda-key" role="group" aria-label="Calendar categories"><span>Scheduled</span><span>Starts or due</span><span>Appointment</span></div>
        <div className="work-agenda-week-grid" role="group" aria-label="Seven-day agenda">
          {days.map(date => <div className="work-agenda-week-cell" key={date} data-selected={date === day}>
            <DayButton day={date} today={today} selected={day} count={countFor(date)} compact onChoose={setDate} />
            <div className="work-agenda-week-events">
              {entriesFor(date).map(item => <button type="button" className="work-agenda-week-event" key={item.id}
                data-kind={item.kind} data-work-occurrence={item.id} data-agenda-placement="week"
                title={item.title} onClick={event => onSelect(item, event.currentTarget)}
                aria-label={`${item.title}, ${fullDate.format(civilDate(date))}, ${item.time}${item.owner ? `, for ${item.owner.name}` : ""}, ${item.status}`}>
                <strong>{item.shortTitle || item.title}</strong><span>{item.time}{item.owner && ` · ${item.owner.name}`}</span>
                {(item.statusTone === "active" || item.statusTone === "expired" || item.status === "Needs your reply") &&
                  <span className="work-agenda-week-status" data-tone={item.statusTone}>{item.status}</span>}
              </button>)}
              {!unknown && entriesFor(date).length === 0 && <span className="work-agenda-week-empty">No items</span>}
            </div>
          </div>)}
        </div>
        <div className="work-agenda-week-detail">{timeline(day)}</div>
      </div>
      <div className="work-agenda-week-compact">
        <div className="work-agenda-day-strip" role="group" aria-label="Jump to a day">
          {days.map(date => <DayButton key={date} day={date} today={today} selected={day} count={countFor(date)} compact onChoose={jumpToDate} />)}
        </div>
        <div role="group" aria-label="Seven-day agenda">
          {days.map(date => <section className="work-agenda-compact-day" key={date}
            aria-labelledby={`${headingId}-compact-${date}`} data-selected={date === day}>{timeline(date, true)}</section>)}
        </div>
      </div>
    </>}
    <p className="work-agenda-footer">Planned entries show expected timing. A recorded run confirms execution.</p>
  </section>;
}
