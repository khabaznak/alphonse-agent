import { Channel, invoke, isTauri } from "@tauri-apps/api/core";
import { useCallback, useSyncExternalStore } from "react";
import { daemonRequest } from "./api";
import { INTEGRATION_AUTHORITY_CHANGED } from "./integrationDiagnostic";
import { CALENDAR_CONFIGURATION_CHANGED } from "./agendaDates";

type ConversationView = "session" | "conversation" | "questions" | "activity" | "owner_work";
type Name = ConversationView | "reminders" | "work" | "household" | "agenda" | "calendar";
type Scope = { local_date?: string; include_personal?: boolean; start_day?: string; end_day?: string };
type Revision = { generation: string; revision: number };
export type ViewBase<T> = { revision: number; data: T };
type Envelope = Revision & { user: string; view: Name; scope: Scope; data: unknown; expires_at?: string };
type Notice = ({ kind: "ready" | "changed" | "heartbeat" } & Revision)
  | { kind: "unsupported" | "denied" | "disconnected" };

type Source<T> = {
  user: string;
  view: Name;
  scope: Scope;
  check: (value: unknown, watched: boolean, base?: ViewBase<T>) => T;
  supportsDelta?: (data: T) => boolean;
  readLegacy: () => Promise<T>;
  // Work needs the paginated Desktop list when series metadata is unavailable.
  legacyList?: boolean;
  requiresLegacy?: (data: T) => boolean;
  timezone?: string;
  periodic?: boolean;
};
type State<T> = {
  data?: T; generation?: string; refreshing?: boolean; failed?: boolean;
  paused?: boolean; denied?: boolean; unsupported?: boolean;
};
type Listener = () => void;
type Session = { generation?: string; applied: number; wanted: number; reading?: boolean; retrying?: boolean };

function validRevision(value: Revision) {
  return typeof value?.generation === "string" && !!value.generation &&
    Number.isSafeInteger(value.revision) && value.revision >= 0;
}

// One window, one local service. Each entry owns one transport and one
// in-flight read. The final listener retires the entry and all its callbacks.
function createEntry<T>(source: Source<T>, periodic: boolean) {
  const { user, view, scope } = source;
  const listeners = new Set<Listener>();
  let state: State<T> = {};
  let current: Session | undefined;
  let closeChannel: (() => void) | undefined;
  let timer: number;
  let expiry: number;
  let focused = !isTauri() || document.hasFocus();
  let suspended = false;

  function publish(next: State<T>) {
    state = next;
    listeners.forEach(listener => listener());
  }
  function reset() {
    current = undefined;
    window.clearTimeout(timer);
    window.clearTimeout(expiry);
  }
  function retire() {
    reset();
    closeChannel?.();
    closeChannel = undefined;
  }
  function fail(denied = false) {
    retire();
    publish({ failed: true, denied });
  }
  function armDeadline() {
    // Rust detects a silent socket. This also protects against a stalled
    // webview channel after two consecutive missing heartbeats.
    window.clearTimeout(timer);
    timer = window.setTimeout(start, 6000);
  }
  function expireAt(at: number) {
    const delay = at - Date.now();
    if (delay <= 0) start();
    else expiry = window.setTimeout(() => expireAt(at), Math.min(delay, 2147483647));
  }
  async function query(generation: string, base?: ViewBase<T>) {
    if (view === "reminders") {
      const data = await daemonRequest<Revision & { expires_at?: string }>(
        "owner_reminder_watch_snapshot", { user, generation });
      return { ...data, data };
    }
    return daemonRequest<Envelope>("desktop_view_snapshot", { user, view, scope, generation,
      ...(base && { base_revision: base.revision }) });
  }
  function schedulePoll() {
    window.clearTimeout(timer);
    timer = window.setTimeout(refresh, view === "reminders" && !source.legacyList ? 5000 : 30000);
  }
  async function refresh(): Promise<T | undefined> {
    const session = current;
    if (!session || session.reading) return;
    session.reading = true;
    publish({ ...state, refreshing: true });
    const requested = session.wanted;
    const base = session.generation && state.generation === session.generation &&
      state.data !== undefined && source.supportsDelta?.(state.data)
      ? { data: state.data, revision: session.applied } : undefined;
    let value: unknown;
    let result: Awaited<ReturnType<typeof query>> | undefined;
    try {
      if (session.generation) {
        result = await query(session.generation, base);
        value = result?.data;
      } else value = await source.readLegacy();
    } catch (error) {
      if (session !== current) return;
      const denied = error instanceof Error && error.message.startsWith("PermissionError:");
      if (denied || session.retrying) {
        fail(denied);
        return;
      }
      // A command can fail while the watch is healthy. Withhold the view
      // and allow one retry on the next live revision frame.
      session.retrying = !periodic;
      session.reading = false;
      publish({ failed: true });
      if (periodic) schedulePoll();
      return;
    }
    if (session !== current) return;
    try {
      if (session.generation) {
        if (!result || !validRevision(result) || result.generation !== session.generation ||
            result.revision < Math.max(requested, session.applied)) {
          throw new Error("Invalid revision");
        }
        if (view !== "reminders" && (!("scope" in result) || result.user !== user || result.view !== view
          || !result.scope || typeof result.scope !== "object" || Array.isArray(result.scope)
          || Object.keys(result.scope).length !== Object.keys(scope).length
          || Object.keys(scope).some(key => result.scope[key as keyof Scope] !== scope[key as keyof Scope]))) throw new Error("Wrong audience");
        if (result.revision < session.wanted) {
          session.reading = false;
          return refresh();
        }
      }
      // Current daemons include visible grant deadlines on legacy workspace
      // reads too. A stalled poll must not extend permission past that time.
      window.clearTimeout(expiry);
      const deadline = (result ?? value as { expires_at?: string } | undefined)?.expires_at;
      if (deadline !== undefined) {
        const at = Date.parse(deadline);
        if (!(at > Date.now())) throw new Error("Expired authorization");
        expireAt(at);
        if (session !== current) return;
      }
      let data: T;
      try {
        data = source.check(value, !periodic, base);
      } catch (error) {
        if (!base) throw error;
        // The server may have forgotten this base. Drop it and ask once
        // for a full snapshot, retaining all audience and revision checks.
        session.reading = false;
        publish({});
        return refresh();
      }
      if (result) session.applied = result.revision;
      session.reading = false;
      session.retrying = false;
      if (periodic) schedulePoll();
      publish({ data, generation: session.generation });
      return data;
    } catch {
      if (session === current) fail();
    }
  }
  function watch() {
    const watchId = crypto.randomUUID();
    let closed = false;
    const onEvent = new Channel<Notice>(notice => {
      if (closed) return;
      if (notice?.kind === "unsupported") {
        retire();
        publish({ unsupported: true });
      } else if (notice?.kind === "disconnected") {
        reset();
        publish({ failed: true });
      } else if (!notice || typeof notice !== "object" || !("revision" in notice) || !validRevision(notice)) {
        fail(notice?.kind === "denied");
      } else if (notice.kind === "ready") {
        reset();
        armDeadline();
        publish({});
        current = { generation: notice.generation, wanted: notice.revision, applied: -1 };
        void refresh();
      } else if (current && notice.generation === current.generation &&
          (notice.kind === "changed" || notice.kind === "heartbeat")) {
        armDeadline();
        current.wanted = Math.max(notice.revision, current.wanted);
        if (current.retrying || current.wanted > current.applied) void refresh();
      }
    });
    armDeadline();
    const registration = Promise.resolve().then(() => view === "reminders"
      ? invoke("watch_reminders", { user, watchId, onEvent })
      : invoke("watch_view", { user, view, scope, watchId, onEvent }));
    void registration.catch(() => { if (!closed) fail(); });
    closeChannel = () => {
      closed = true;
      // StrictMode can unmount before registration returns.
      void registration.then(() => invoke(view === "reminders" ? "unwatch_reminders" : "unwatch_view", { watchId })).catch(() => {});
    };
  }
  function start() {
    retire();
    if (!focused || suspended || document.hidden) {
      publish({ paused: true });
      return;
    }
    publish({});
    if (periodic) {
      current = { wanted: 0, applied: -1 };
      void refresh();
    } else watch();
  }
  function retry() {
    if (current) void refresh();
    else start();
  }
  function changed(event: Event) {
    if (periodic || (event instanceof CustomEvent && event.detail === "authority")) start();
  }
  // An unhidden WebKit document can be behind another window. Only a focus
  // event may undo a blur, even across pageshow and visibility changes.
  function blur() { focused = false; start(); }
  function focus() {
    if (periodic && !source.periodic && isTauri()) return; // Watch re-probes capability on focus.
    const resume = !focused || state.unsupported;
    focused = true;
    if (resume) start();
    else if (periodic) void refresh();
  }
  function hide() { suspended = true; start(); }
  function show() { if (suspended) { suspended = false; start(); } }
  function listen() {
    window.addEventListener(INTEGRATION_AUTHORITY_CHANGED, start);
    if (view === "reminders") window.addEventListener("owner-reminders-changed", changed);
    if (view === "calendar" || (view === "agenda" && periodic)) window.addEventListener(CALENDAR_CONFIGURATION_CHANGED, start);
    window.addEventListener("blur", blur);
    window.addEventListener("focus", focus);
    window.addEventListener("pagehide", hide);
    window.addEventListener("pageshow", show);
    document.addEventListener("visibilitychange", start);
    start();
  }
  function stop() {
    retire();
    window.removeEventListener(INTEGRATION_AUTHORITY_CHANGED, start);
    window.removeEventListener("owner-reminders-changed", changed);
    window.removeEventListener(CALENDAR_CONFIGURATION_CHANGED, start);
    window.removeEventListener("blur", blur);
    window.removeEventListener("focus", focus);
    window.removeEventListener("pagehide", hide);
    window.removeEventListener("pageshow", show);
    document.removeEventListener("visibilitychange", start);
  }
  return { listeners, listen, stop, retry, refresh, snapshot: () => state };
}

type Entry<T> = ReturnType<typeof createEntry<T>>;
const entries = new Map<string, Entry<unknown>>();
const empty = {};
function useEntry<T>(source: Source<T>, active: boolean, periodic: boolean) {
  // All query inputs must be included in this key. Fallback channels are
  // separate because the widget and Work use different legacy endpoints.
  const key = active && source.user ? JSON.stringify([source.user, source.view, source.scope, source.timezone,
    periodic ? source.legacyList ? "list" : "poll" : "watch"]) : "";
  const subscribe = useCallback((listener: Listener) => {
    if (!key) return () => {};
    let entry = entries.get(key);
    if (!entry) {
      entry = createEntry(source, periodic);
      entries.set(key, entry);
    }
    entry.listeners.add(listener);
    if (entry.listeners.size === 1) entry.listen();
    return () => {
      entry.listeners.delete(listener);
      if (!entry.listeners.size) {
        entries.delete(key);
        entry.stop();
      }
    };
  }, [key]);
  const get = () => entries.get(key) as Entry<T> | undefined;
  const state: State<T> = useSyncExternalStore(subscribe, () => get()?.snapshot() ?? empty, () => empty);
  return { ...state, retry: () => get()?.retry(), refresh: async () => get()?.refresh() };
}

export function useClientView<T>(source: Source<T>, active: boolean) {
  const direct = source.periodic || !isTauri();
  const watch = useEntry(source, active && !direct, false);
  const legacy = direct || !!watch.unsupported || (watch.data !== undefined && !!source.requiresLegacy?.(watch.data));
  const poll = useEntry(source, active && legacy, true);
  return { ...(legacy ? poll : watch), legacy };
}

// These legacy reads are coordinated by the existing Desktop cycle. Never
// install a second interval or downgrade on a timeout or a permission error.
export function useConversationWatch<T>(user: string, view: ConversationView, scope: Scope,
    active: boolean, check: Source<T>["check"], supportsDelta?: Source<T>["supportsDelta"]) {
  const direct = !isTauri();
  const watch = useEntry<T>({ user, view, scope, check, supportsDelta,
    readLegacy: async () => { throw new Error("Expected a live conversation subscription"); },
  }, active && !direct, false);
  return { ...watch, legacy: direct || !!watch.unsupported };
}
