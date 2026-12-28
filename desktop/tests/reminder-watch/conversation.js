// Added only to the native Dojo build. Drive the actual composer and timeline.
import { invoke } from "@tauri-apps/api/core";

const delay = ms => new Promise(resolve => setTimeout(resolve, ms));
const log = (op, fields = {}) => invoke("daemon_request", {method: "dojo_observation", params: {op, ...fields}});
function check(test, detail) {
  if (!test) throw new Error(detail);
}
async function until(predicate, detail, timeout = 5000) {
  const deadline = performance.now() + timeout;
  while (!(await predicate())) {
    check(performance.now() < deadline, "Timed out waiting for " + detail);
    await delay(25);
  }
}
async function capture(name) {
  await delay(130);
  await invoke("dojo_capture", { name });
  await delay(250);
}

// Keep keyboard focus in the user's application. WebKit DOM focus is real.
let focused = true;
Object.defineProperties(document, {
  hasFocus: { value: () => focused },
  hidden: { value: false },
});
for (const type of ["focus", "blur", "pagehide", "pageshow", "visibilitychange"]) {
  (type === "visibilitychange" ? document : window).addEventListener(type, event => {
    if (event.isTrusted) event.stopImmediatePropagation();
    void log("lifecycle", { type, trusted: event.isTrusted });
  });
}
function focus(value) {
  focused = value;
  window.dispatchEvent(new Event(value ? "focus" : "blur"));
}

const panel = () => document.querySelector("#conversation-timeline");
const input = () => document.querySelector(".composer textarea");
const row = index => panel().querySelector('[data-conversation-message-id="owner:' +
  index.toString(16).padStart(32, "0") + '"]');
const rect = el => el.getBoundingClientRect();
const offset = el => rect(el).top - rect(panel()).top;
const has = text => document.body.textContent.includes(text);
const count = () => document.querySelector(".work-navigation-count")?.textContent ?? "";
const all = (record, value) => Object.values(record).every(entry => entry === value);
const draft = "Could we also bring a folding chair?";
const end = "What time should I ask Sam to meet us?";
const start = "Picnic checklist for Saturday";
function typeDraft(textarea) {
  textarea.focus({ preventScroll: true });
  Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, "value").set.call(textarea, draft);
  textarea.dispatchEvent(new Event("input", { bubbles: true }));
  textarea.setSelectionRange(8, 12);
}

async function continuity(mode) {
  const textarea = input(), timeline = panel(), anchor = row(4);
  typeDraft(textarea);
  await delay(100);
  timeline.scrollTop += offset(anchor) - 5;
  await delay(200);
  const sample = () => ({
    focused: document.activeElement === textarea, sameComposer: textarea === input(),
    left: rect(textarea).left, top: rect(textarea).top, text: textarea.value === draft,
    selection: [textarea.selectionStart, textarea.selectionEnd],
    anchor: offset(anchor), connected: anchor.isConnected, scroll: timeline.scrollTop,
    count: count(), messages: timeline.querySelectorAll("article.conversation-message").length,
  });
  const initial = sample();
  check(initial.anchor >= 0 && initial.anchor < 10 && initial.text && initial.focused, "No reading anchor");
  await capture("loaded");
  const before = await log("baseline", sample());
  const violations = new Set();
  function observe() {
    const now = sample();
    for (const key of ["focused", "sameComposer", "text", "selection", "left", "top", "anchor", "connected", "scroll"]) {
      if (JSON.stringify(initial[key]) !== JSON.stringify(now[key])) violations.add(key);
    }
  }
  const observer = new MutationObserver(observe);
  observer.observe(document.querySelector(".conversation"), { subtree: true, childList: true, characterData: true });
  timeline.addEventListener("scroll", observe);
  textarea.addEventListener("blur", observe);
  await delay(11200);
  const idle = await log("idle", sample());
  check(JSON.stringify(before.reads) === JSON.stringify(idle.reads), "Repeated idle snapshots");
  if (mode === "watch") {
    check(!idle.old.session && before.widgetReads === idle.widgetReads, "Idle session poll or widget refresh");
    check(all(idle.peers, 1) && JSON.stringify(before.old) === JSON.stringify(idle.old), "Mixed refresh paths");
  } else {
    check(all(idle.peers, 0) && idle.old.owner_work > before.old.owner_work &&
      idle.old.questions > before.old.questions && idle.old.activity > before.old.activity, "Missing legacy reads");
  }
  await log("arrival");
  await until(() => has(start) && count() === "1", "long reply and one current decision", 13000);
  await log("arrived", sample());
  await capture("reading");
  observe();
  observer.disconnect();
  timeline.removeEventListener("scroll", observe);
  textarea.removeEventListener("blur", observe);
  await log("reading", { ...sample(), violations: [...violations] });
  check(!violations.size, "Interrupted reading or writing: " + [...violations].join(", "));
  timeline.scrollTop = timeline.scrollHeight;
  await delay(200);
  check(rect(row(13)).bottom < rect(timeline).bottom + 1 && row(13).textContent.includes(end), "New reply unreachable");
  await capture("bottom");
  await log("answer");
  await until(() => row(14) && !count(), "short reply and question retired", 13000);
  await delay(250);
  const gap = () => timeline.scrollHeight - timeline.scrollTop - timeline.clientHeight;
  await log("followed", { ...sample(), gap: gap() });
  check(gap() <= 2, "No longer following the latest reply");
  await capture("followed");
  await log("repeat");
  await until(() => row(15) && count() === "1", "second long reply and question", 13000);
  await capture("long");
  const longOffset = offset(row(15));
  await log("long", { ...sample(), longOffset });
  check(longOffset >= 0 && longOffset <= 24 && rect(row(15)).height > timeline.clientHeight,
    "Following reader cannot see the beginning of the long reply");
  if (mode === "poll") {
    await log("upgrade");
    focus(false);
    await delay(150);
    focus(true);
    await until(async () => all((await log("status")).peers, 1), "upgrade to compatible peer");
  } else {
    await log("disconnect");
    await until(async () => all((await log("status")).peers, 1) && has(start), "reconnected views");
  }
  await capture("reconnected");
  await log("reconnected", { ...sample(), longOffset: offset(row(15)) });
  check(Math.abs(offset(row(15)) - longOffset) < 2, "Long reply lost after reconnect");
  check(textarea === input() && textarea.value === draft && document.activeElement === textarea,
    "Draft lost after reconnect");
  document.querySelector(".work-navigation-link").click();
  const attention = () => document.querySelector(".wd-attention");
  await until(() => attention()?.textContent.includes("Should I reserve the table?"), "current decision in Work");
  check(count() === "1" && !attention().textContent.includes(end), "An earlier decision is still actionable");
  await capture("decision");
  await log("decision", { count: count(), current: true, previous: false });
}

async function interrupt({ mode, target, marker }) {
  const session = target === "session";
  const stable = state => session && mode === "deny" ? all(state.peers, 0) : Object.entries(state.peers).every(([view, peers]) => peers === (view === target ? 0 : 1));
  await until(() => !marker || has(marker), "initial source");
  const verifyWorking = async () => {
    if (target !== "activity") return;
    await until(() => document.querySelector(".agent-status")?.textContent.includes("Working"), "working status");
    const card = panel().querySelector("article.task-progress-bubble");
    check(card && rect(card).bottom <= rect(panel()).bottom + 1 && rect(card).top >= rect(panel()).top,
      "Activity card clipped while following");
  };
  if (target === "activity") {
    panel().scrollTop = panel().scrollHeight;
    await delay(200);
    await verifyWorking();
  }
  await capture("loaded");
  const history = [];
  const observer = new MutationObserver(() => {
    if (has("Stale reply")) history.push("stale");
  });
  observer.observe(document.body, { subtree: true, childList: true, characterData: true });
  const before = await log("interrupt");
  await until(async () => {
    const state = await log("status");
    if (!stable(state)) return false;
    return mode === "deny" ? state.denied && (!marker || !has(marker))
      : state.old[target] > before.old[target] && (!marker || has("Current plan"));
  }, mode === "deny" ? "denial clears source" : "independent rollback");
  await log("replacement");
  await delay(2000);
  const after = await log("late", { history, visible: has("Current plan"), stale: has("Stale reply") });
  check(!history.length && !has("Stale reply") && stable(after), "Obsolete response or sibling disconnected");
  check(!after.staleAdoptions, "Retired session adopted a waiting message");
  check(after.reads[target] === before.reads[target] + 1, "Extra snapshot");
  if (mode === "deny") {
    check(JSON.stringify(before.old) === JSON.stringify(after.old) && (!marker || !has(marker)), "Unsupported fallback after denial");
  } else check(!marker || has("Current plan"), "Fresh legacy result overwritten");
  observer.disconnect();
  if (mode === "rollback") await verifyWorking();
  await capture(mode);
  if (mode === "deny") {
    const copy = {session: "Retry session", conversation: "Retry history", questions: "Retry questions", owner_work: "Retry saved work", activity: "Retry activity"};
    const retry = [...document.querySelectorAll("button")].find(button => button.textContent === copy[target]);
    check(retry, "Missing retry after denial");
    await log("allow");
    retry.click();
    await until(async () => all((await log("status")).peers, 1) && (session
      ? row(12) && document.querySelector(".agent-status .connected") : has("Current plan")), "retry reauthorized");
    await verifyWorking();
    await capture("authorized");
  }
}

async function legacyLease() {
  const copies = () => Array.from(panel().querySelectorAll("article.conversation-message"))
    .filter(row => row.textContent.includes("The picnic table reservation is confirmed.")).length;
  let most = 0;
  const observer = new MutationObserver(() => { most = Math.max(most, copies()); });
  observer.observe(panel(), { subtree: true, childList: true, characterData: true });
  await capture("loaded");
  const before = await log("offer");
  await until(async () => copies() && (await log("status")).receipts.length === 2,
    "legacy redelivery and second acknowledgement", 9000);
  await delay(1400);
  observer.disconnect();
  const after = await log("confirmed", { copies: copies(), most });
  check(after.old.session > before.old.session && all(after.peers, 0) && after.leases.join() === "1,2"
    && after.receipts.join() === "1,2" && most === 1 && copies() === 1,
    "Lost or repeated legacy delivery after dropped acknowledgement");
  await capture("confirmed");
}

function visibleText(text) {
  const walker = document.createTreeWalker(panel(), NodeFilter.SHOW_TEXT);
  for (let node; (node = walker.nextNode());) {
    if (!node.data.includes(text)) continue;
    const range = document.createRange();
    range.selectNodeContents(node);
    const bounds = range.getBoundingClientRect();
    const viewport = rect(panel());
    if (bounds.height > 0 && bounds.top >= viewport.top && bounds.bottom <= viewport.bottom) return true;
  }
  return false;
}

async function restart() {
  const toggle = document.querySelector('[aria-label="Toggle At hand"]');
  const drawer = () => document.querySelector("#at-hand");
  const notes = text => drawer().querySelector('[aria-label="Garden notes content"]')?.textContent.includes(text);
  const reminder = text => drawer().querySelector(".reminder-widget")?.textContent.includes(text);
  const progress = text => panel()?.querySelector("article.task-progress-bubble")?.textContent.includes(text);
  const alert = () => document.querySelector(".owner-reminder-alert");
  const answer = "The north gate is open until sunset.";
  await until(async () => count() === "1" && progress("Checking gate hours") &&
    (await log("status")).waitChecks > 0, "active task adopted with unanswered question");
  toggle.click();
  await until(() => !drawer().hidden, "open At hand");
  drawer().querySelector('[aria-label="Add widget"]').click();
  Array.from(drawer().querySelectorAll("button")).find(node => node.textContent === "Add Reminders").click();
  await until(() => reminder("Check the oven") && notes("Meet at the green bench"), "reminders and widget context");
  await capture("loaded");
  const before = await log("disconnect");
  check(before.reminderPeers === 1 && !before.pickups && !before.acks, "Missing reminders or premature pickup");
  await until(async () => {
    const state = await log("status");
    return all(state.peers, 1) && Object.keys(state.reads).every(k => state.reads[k] > before.reads[k])
      && state.reminderPeers === 1 && state.reminderReads > before.reminderReads && state.widgetReads > before.widgetReads
      && reminder("Restored plan") && notes("Meet at the east table") && progress("Verifying closing time")
      && count() === "1" && alert()?.textContent.includes("Collect parcel");
  }, "reauthorized work, reminders, question, widget and delivery", 8500);
  check(!notes("green bench") && !reminder("Check the oven"), "Prior daemon context survived restart");
  await until(() => visibleText("Verifying closing time"), "restored progress in viewport");
  await capture("restored");
  await log("restored", { progressVisible: true, count: count(), reminder: true, widget: true, working: true });
  alert().querySelector("button").click();
  await until(() => !alert(), "reminder acknowledged");
  const pending = await log("finish");
  await until(async () => {
    const state = await log("status");
    return state.acks && state.cueAcks && state.widgetReads > pending.widgetReads
      && state.reads.conversation > pending.reads.conversation && notes("Meet near the north gate")
      && panel().textContent.includes(answer) && !progress("Verifying closing time");
  }, "answer, history, activity and updated widget after completion", 7500);
  await capture("updated");
  drawer().querySelector('[aria-label="Close At hand"]').click();
  await delay(1300);
  const replies = Array.from(panel().querySelectorAll("article.conversation-message"))
    .filter(node => node.textContent.includes(answer)).length;
  check(visibleText(answer), "Recovered answer outside the reading viewport");
  const recovered = await log("recovered", { answerVisible: true, count: count(), replies });
  check(replies === 1 && recovered.pickups === 1 && recovered.acks === 1 && recovered.cues === 1
    && recovered.cueAcks === 1 && count() === "1" && !alert() && !recovered.old.session,
    "Missing or repeated delivery, lost decision, or general polling");
  await capture("recovered");
  document.querySelector(".work-navigation-link").click();
  await until(() => document.querySelector(".wd-attention")?.textContent.includes("Bring the picnic mat?"),
    "original decision in Work");
  await capture("decision");
}

async function interruptedRequest(mode) {
  const original = "c".repeat(32), fresh = "b".repeat(32);
  const question = "Bring the picnic mat?";
  const reply = "Yes. There is room beside the bench for a folding chair.";
  const logNode = () => document.getElementById("conversation-work-log-" + original);
  const uncertain = () => has("reopen Desktop") || has("unavailable or unconfirmed") ||
    has("previous message or answer could not be confirmed");
  const sentNothing = state => !state.submissions && !state.pickupIds.length && !state.ackIds.length;
  await until(async () => count() === "1" && has("Checking gate hours") &&
    has("Send after the waiting request") && (await log("status")).waitChecks >= 2,
    "Desktop to track the original request");
  await capture("loaded");
  const before = await log("disconnect");
  check(sentNothing(before), "Unexpected command while waiting");
  await until(async () => {
    const state = await log("status");
    return all(state.peers, 1) && Object.keys(state.reads).every(k => state.reads[k] > before.reads[k]) &&
      state.stoppedChecks > 0 && !has("Checking gate hours") && count() === "1" && panel().textContent.includes(question);
  }, "new session, status and original decision after restart", 8500);
  if (mode === "unknown") {
    await until(uncertain, "explicit uncertainty when the replacement has no evidence");
    await delay(3300);
    check(!has("Request cancelled") && uncertain(), "Cancellation inferred from absence of status");
    check(sentNothing(await log("restored", { uncertain: true })), "Unexpected retry in uncertain state");
    await capture("uncertain");
    if (!logNode().open) logNode().querySelector("summary").click();
    await until(() => logNode().innerText.includes("Outcome unconfirmed"), "work log preserves uncertainty");
    panel().scrollTop = panel().scrollHeight;
    await until(() => visibleText("Work stopped before the outcome could be confirmed."), "unconfirmed work in view");
    check(!logNode().innerText.includes("Cancelled") && uncertain(), "Contradictory cancellation verdict");
    await capture("interrupted");
    return;
  }
  await until(() => visibleText("Request cancelled") && !uncertain(), "visible cancellation without stale recovery instructions");
  const originalRow = panel().querySelector('[data-conversation-message-id="' + original + '"]');
  check(originalRow?.textContent.includes("Could you check the north gate hours?") &&
    panel().textContent.indexOf("Request cancelled") > panel().textContent.indexOf(originalRow.textContent),
    "Cancellation lost its original request");
  await capture("cancelled");
  if (!logNode().open) logNode().querySelector("summary").click();
  await until(() => logNode().innerText.includes("This request was cancelled."), "matching cancellation in the original work log");
  panel().scrollTop = panel().scrollHeight;
  await until(() => visibleText("This request was cancelled."), "readable cancellation detail after scrolling");
  await capture("worklog");
  check(sentNothing(await log("restored", { cancellationVisible: true, logCancelled: true })), "Cancelled turn was retried");
  if (logNode().open) logNode().querySelector("summary").click();
  typeDraft(input());
  const send = () => document.querySelector('.composer button[aria-label="Send"]');
  await until(() => send() && !send().disabled && input().value === draft, "send a fresh request without reopening");
  send().click();
  await until(async () => {
    const state = await log("status");
    return state.ackIds.length && !input().value && visibleText(reply);
  }, "fresh answer in viewport", 7500);
  await delay(3300);
  const answerVisible = visibleText(reply);
  const recovered = await log("recovered", { answerVisible, count: count() });
  check(recovered.submissions === 1 && recovered.pickupIds.join() === fresh && recovered.ackIds.join() === fresh &&
    answerVisible && count() === "1" && !uncertain() && has("Request cancelled") &&
    panel().textContent.split(reply).length === 2 && panel().textContent.split(draft).length === 2,
    "Old request was replayed, the fresh exchange was duplicated, or the decision was lost");
  await capture("recovered");
  document.querySelector(".work-navigation-link").click();
  await until(() => document.querySelector(".wd-attention")?.textContent.includes(question), "original decision in Work");
  await capture("decision");
}

async function activityChanges() {
  const card = name => panel().querySelector('article.task-progress-bubble[data-task-id="' + name + '"]');
  const matches = (name, text) => card(name)?.textContent.includes(text);
  const scrollEnd = () => { panel().scrollTop = panel().scrollHeight; };
  await until(() => matches("route", "Checking the north gate") && matches("bench", "Shaded bench located")
    && matches("cooler", "Cooler packed"), "all initial task cards");
  const editor = input(), anchor = row(4), bench = card("bench").querySelector("details");
  bench.querySelector("summary").click();
  typeDraft(editor);
  scrollEnd();
  await capture("loaded");
  panel().scrollTop += offset(anchor) - 5;
  await delay(200);
  const top = offset(anchor);
  check(top >= 0 && top < 10, "Missing reading anchor during activity changes");
  const editorTop = rect(editor).top;
  async function advance(revision, ready) {
    const started = performance.now();
    await log("advance");
    await until(ready, "activity revision " + revision);
    const elapsed = Math.round(performance.now() - started);
    await delay(150);
    const state = {
      revision, elapsed, anchor: offset(anchor), editorTop: rect(editor).top, focused: document.activeElement === editor,
      selection: [editor.selectionStart, editor.selectionEnd], text: editor.value === draft,
      preserved: bench.isConnected && bench.open && matches("bench", "Shaded bench located"),
      tasks: Array.from(panel().querySelectorAll("article.task-progress-bubble"), node => node.dataset.taskId),
    };
    await log("progress", state);
    check(state.preserved && state.tasks.length === (revision < 3 ? 3 : 2), "Unrelated work log lost or duplicated");
    check(!has("Checking the north gate") && (revision < 3 ? has("Cooler packed") : !has("Cooler packed")),
      "Stale or missing task after activity update");
    check(state.focused && state.text && state.selection.join() === "8,12" && editor === input()
      && anchor.isConnected && Math.abs(state.anchor - top) < 1 && state.editorTop === editorTop,
      "Activity change interrupted reading or writing");
  }
  await advance(2, () => matches("route", "Checking the east gate"));
  await advance(3, () => !card("cooler") && matches("route", "Checking the east gate"));
  await capture("reading");
  await advance(4, () => card("route")?.querySelector("summary")?.textContent.includes("Completed")
    && matches("route", "East gate confirmed"));
  scrollEnd();
  await capture("completed");
  const before = await log("rejoin");
  await until(async () => {
    const state = await log("status");
    return state.reads.activity > before.reads.activity && all(state.peers, 1)
      && matches("route", "East gate confirmed") && matches("bench", "Shaded bench located");
  }, "fresh activity after reconnect");
  check(!card("cooler") && !has("Checking the east gate") && editor === input() && editor.value === draft
    && document.activeElement === editor, "Reconnect restored obsolete activity or lost the draft");
  scrollEnd();
  await capture("reconnected");
}

async function run() {
  const scenario = await log("boot");
  const { mode, compact } = scenario;
  if (compact) await capture("compact");
  await until(() => innerWidth === (compact ? 760 : 1120), "window size");
  await until(() => panel() && input() && document.querySelector(".agent-status .connected"), "Conversation");
  await until(() => row(4) && row(12), "prior history");
  if (mode !== "poll" && mode !== "lease") await until(async () => all((await log("status")).peers, 1), "all views");
  await delay(500);
  await log("visible", { width: innerWidth, height: innerHeight });
  if (mode === "watch" || mode === "poll") await continuity(mode);
  else if (mode === "lease") await legacyLease();
  else if (mode === "restart") await restart();
  else if (mode === "cancel" || mode === "unknown") await interruptedRequest(mode);
  else if (mode === "delta") await activityChanges();
  else await interrupt(scenario);
  await log("done", { navigations: performance.getEntriesByType("navigation").length });
}
run().catch(async error => {
  await capture("failure");
  await log("fail", { error: String(error), shown: document.body.innerText.slice(0, 1400) });
});
