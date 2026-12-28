// Imported only in the disposable build. All records come from views.py.
import { createElement } from "react";
import { createRoot } from "react-dom/client";
import { invoke } from "@tauri-apps/api/core";
import { HouseholdWorkspace } from "./HouseholdWorkspace";
import { WorkDashboard } from "./WorkDashboard";

const delay = ms => new Promise(resolve => setTimeout(resolve, ms));
const log = (op, fields = {}) => invoke("daemon_request", {method: "dojo_observation", params: {op, ...fields}});
const check = (pass, label) => { if (!pass) throw new Error(label); };
const capture = async name => {
  await delay(100);
  await invoke("dojo_capture", {name});
  await delay(250);
};
async function until(predicate, label, timeout = 5000) {
  const start = performance.now();
  while (!(await predicate())) {
    check(performance.now() - start < timeout, "Timed out waiting for " + label);
    await delay(25);
  }
}

// Keep the real desktop available to its user. Script lifecycle events
// independently of OS window activation, but use actual DOM focus and layout.
let focused = true, hidden = false;
const nativeFocus = document.hasFocus.bind(document);
Object.defineProperties(document, {
  hidden: {get: () => hidden},
  hasFocus: {value: () => focused},
});
for (const key of ["focus", "blur", "visibilitychange", "pagehide", "pageshow"]) {
  (key === "visibilitychange" ? document : window).addEventListener(key, event => {
    if (event.isTrusted && ["blur", "focus", "visibilitychange"].includes(key)) event.stopImmediatePropagation();
    void log("event", {key, focused, hidden, trusted: event.isTrusted, nativeFocus: nativeFocus()});
  });
}
function switchFocus(state) {
  focused = state;
  window.dispatchEvent(new Event(state ? "focus" : "blur"));
}

const first = "Garden repairs", second = "Family picnic", privateRow = "Private piano lesson";
const next = "Lunch next week", stale = "Stale response", restored = "Restored lunch";
const markers = [first, second, privateRow, next, stale, restored, "Fresh shared plan", "Shared lunch", "Pack sunscreen",
  "Garden brunch", "Trail walk", "Forest hike", "Calendar call", "Send a Desktop reminder", "Bring snacks"];
let view, owner, mode, compact;
const nav = title => document.querySelector('.shell-navigation button[title="' + title + '"]');
const selector = () => ({household: ".household-workspace", work: ".work-dashboard", agenda: ".work-dashboard-agenda"})[view];
const panel = () => document.querySelector("#root " + selector());
const text = () => panel()?.textContent || "";
const has = marker => text().includes(marker);
const label = title => [...panel().querySelectorAll("button")].find(button => button.innerText.trim() === title);
const history = [];
const exposed = () => markers.filter(has);
const observer = new MutationObserver(() => {
  const state = exposed().join(" | ");
  if (history.at(-1) !== state) history.push(state);
});

function duplicateConsumer() {
  const aside = document.body.appendChild(document.createElement("div"));
  aside.hidden = true;
  const root = createRoot(aside);
  const props = {active: true, connected: true, actor: owner, user: owner, isAdmin: true,
    memberName: "Jo Rivera", timezone: "UTC", ownerRemindersEnabled: false, questions: [], questionsReady: true};
  root.render(createElement(view === "household" ? HouseholdWorkspace : WorkDashboard, props));
  return {has: value => aside.textContent.includes(value), close() { root.unmount(); aside.remove(); }};
}

function firstControl() {
  const query = {household: ".household-efforts li button", work: ".wd-pane[aria-labelledby=wd-projects] .wd-item-button",
    agenda: "button.work-agenda-row"};
  return panel().querySelector(query[view]);
}

async function idle() {
  await until(() => firstControl(), "first action");
  const control = firstControl();
  control.scrollIntoView({block: "center"});
  control.focus({preventScroll: true});
  await capture("loaded");
  const sample = () => ({
    markers: exposed(), connected: control.isConnected, focused: document.activeElement === control,
    left: control.getBoundingClientRect().left, top: control.getBoundingClientRect().top,
    scroll: [window.scrollY, ...[...document.querySelectorAll("#root .workspace-panel:not([hidden]), #root .wd-stage, #root .household-workspace")].map(e => e.scrollTop)],
  });
  const initial = sample();
  check(initial.focused && has(first), "First control did not take focus");
  const violations = new Set();
  function verify() {
    const value = sample();
    for (const key of ["connected", "focused", "left", "top", "scroll"]) {
      if (JSON.stringify(initial[key]) !== JSON.stringify(value[key])) violations.add(key);
    }
    if (!has(first)) violations.add("blanked");
  }
  const listen = new MutationObserver(verify);
  listen.observe(panel(), {subtree: true, childList: true, characterData: true});
  control.addEventListener("blur", verify);
  const start = await log("baseline", initial);
  await delay(31600);
  const end = await log("idle", sample());
  check(end.oldReads - start.oldReads === (mode === "poll" ? 1 : 0), "Unexpected legacy read count");
  check(end.watchReads === start.watchReads, "Unexpected idle watched read");
  verify();
  if (mode === "watch") {
    check(start.peers === 1 && end.peers === 1 && end.oldReads === 0, "Wrong idle path");
    const duplicate = duplicateConsumer();
    await until(() => duplicate.has(first), "second consumer");
    const shared = await log("shared");
    check(shared.peers === 1 && shared.watchReads === end.watchReads &&
          shared.registrations === end.registrations, "Duplicate subscription or read");
    await log("delayed", {name: "Shared lunch"});
    await until(async () => (await log("status")).watchReads > shared.watchReads, "pending refresh");
    await capture("pending");
    check(has(second) && duplicate.has(second), "Missing rows during refresh");
    await until(() => has("Shared lunch") && duplicate.has("Shared lunch"), "coherent refresh");
    duplicate.close();
    const surviving = await log("surviving", sample());
    check(surviving.peers === 1 && surviving.watchReads === shared.watchReads + 1, "Second close retired shared view");
    const changed = await log("change", {name: "Bring snacks"});
    await until(() => has("Bring snacks"), "ordinary update");
    const visible = await log("updated", sample());
    check(visible.ms - changed.ms <= 1000 && visible.watchReads === surviving.watchReads + 1, "Late or redundant update");
    await log("silent", {name: "Pack sunscreen"});
    await until(() => has("Pack sunscreen"), "heartbeat reconciliation", 4000);
    const repaired = await log("repaired", sample());
    await log("burst", {name: stale});
    await until(() => has("Garden brunch"), "coalesced notice");
    const settled = await log("settled", sample());
    check(!history.some(row => row.includes(stale)), "Stale catch-up rendered");
    check(settled.watchReads === repaired.watchReads + 2, "Burst read count");
  } else {
    check(!end.watchReads && !end.peers, "Old service opened a watch");
  }
  verify();
  listen.disconnect();
  control.removeEventListener("blur", verify);
  await log("continuous", {violations: [...violations], ...sample()});
  await capture("settled");
  check(!violations.size, "Lost continuity: " + [...violations].join(", "));
  if (mode === "poll") {
    await log("upgrade");
    switchFocus(false);
    await until(() => !has(first), "clear before upgrade");
    switchFocus(true);
    await until(async () => has(first) && (await log("status")).peers === 1, "compatible service");
    await log("upgraded", {markers: exposed()});
  }
  nav("Conversation").click();
  await until(async () => (await log("status")).peers === 0 && !has(first), "last consumer release");
  await log("closed");
}

async function fault() {
  if (view === "household") {
    check(!has(privateRow), "Shared audience shows private plan");
    label("Only you").click();
    await until(() => has(privateRow), "personal scope");
  }
  check(has(privateRow), "Expected a private marker");
  await capture("loaded");
  if (mode === "wake") {
    window.dispatchEvent(new Event("pagehide"));
    await until(async () => !has(first) && (await log("status")).peers === 0, "suspend clear");
    await log("restart");
    window.dispatchEvent(new Event("pageshow"));
    await until(() => has(restored) && !has(second), "fresh view after wake");
    await log("awake", {markers: exposed()});
    await capture("awake");
    return;
  }
  const privacy = mode === "scope" || mode === "blur";
  const start = await log(privacy ? "delayed" : "interrupt", {name: stale});
  await until(async () => (await log("status")).watchReads > start.watchReads, "delayed read");
  if (privacy) {
    if (mode === "blur") {
      switchFocus(false);
      await until(() => !has(privateRow) && !has(first), "blur clear");
      hidden = true;
      document.dispatchEvent(new Event("visibilitychange"));
      hidden = false;
      document.dispatchEvent(new Event("visibilitychange"));
      window.dispatchEvent(new Event("pageshow"));
    } else if (view === "household") {
      label("Shared").click();
      await until(() => !has(privateRow) && has(first), "new shared audience");
    } else if (view === "work") {
      const selector = panel().querySelector(".wd-scope select");
      selector.value = "jo-family";
      selector.dispatchEvent(new Event("change", {bubbles: true}));
      await until(() => has(first) && !has(privateRow), "member filter");
    } else {
      label("Back to today").parentElement.querySelector('[title="Next week"]').click();
      await until(() => has(next) && !has(privateRow), "new date range");
    }
    const offset = history.length;
    await log("withheld", {markers: exposed()});
    await delay(1550);
    await capture("withheld");
    check(!has(privateRow) && !history.slice(offset).some(row => row.includes(privateRow) || row.includes(stale)), "Late read exposed private row");
    const covered = await log("late", {markers: exposed()});
    if (mode === "scope" && view === "work") {
      await log("change", { name: "Member left" });
      await until(() => has("member’s work is unavailable"), "member departure");
      const select = panel().querySelector(".wd-scope select");
      check(select.value === "jo-family" && !has(privateRow) && !has(first), "Broadened the selected audience");
      await capture("departed");
      select.value = "";
      select.dispatchEvent(new Event("change", { bubbles: true }));
      await until(() => has(privateRow), "explicit return to visible work");
      await log("returned", { markers: exposed() });
    }
    if (mode === "blur") {
      check(!has(first) && !covered.peers && covered.watchReads === start.watchReads + 1, "Read while blurred");
      switchFocus(true);
      await until(() => has(first), "refocus");
      await capture("refocused");
    }
  } else if (mode === "deny") {
    await until(async () => !has(first) && !has(privateRow) && (await log("status")).denied, "denial");
    await delay(1650);
    const withheld = await log("withheld", {markers: exposed()});
    check(!withheld.peers && !withheld.oldReads && !has(privateRow) && !has(stale), "Denial leaked or downgraded");
    await capture("denied");
  } else {
    await until(() => has(restored), "replacement");
    await log("replacement", {markers: exposed()});
    await delay(1650);
    const late = await log("late", {markers: exposed()});
    check(has(restored) && !history.some(row => row.includes(stale)), "Stale replacement");
    check(late.oldReads === (mode === "rollback" ? 1 : 0), "Wrong recovery path");
    await capture("replacement");
  }
}

async function combined() {
  const reminder = "Send a Desktop reminder";
  await until(() => has("Trail walk") && has(reminder) && has("Calendar call"), "all sources");
  await capture("loaded");
  const before = await log("combinedChange", {markers: exposed()});
  check(before.peers === 1 && before.agendaPeers === 1 && before.reminderPeers === 1, "Missing subscription");
  await until(() => has("Forest hike") && has("Shared lunch") && !has(reminder), "updated sources");
  await capture("settled");
  const after = await log("settled", {markers: exposed()});
  check(has("Calendar call") && !has("Trail walk") && !has(second), "Mixed sources");
  const meeting = [...panel().querySelectorAll("button.work-agenda-row")].find(row => row.textContent.includes("Calendar call"));
  meeting.scrollIntoView({block: "center"});
  await capture("calendar");
  check(before.calendarReads === 1 && after.calendarReads === 1, "Local edit reloaded calendar");
  for (const key of ["watchReads", "agendaReads", "reminderReads"]) {
    check(before[key] === 1 && after[key] === 2, "Unexpected reads for " + key);
  }
  nav("Conversation").click();
  await until(async () => {
    const state = await log("status");
    return !state.peers && !state.agendaPeers && !state.reminderPeers;
  }, "all subscriptions released");
  await log("closed");
}

async function start() {
  ({mode, view, owner, compact} = await log("boot"));
  if (compact) await capture("compact");
  await until(() => innerWidth === (compact ? 760 : 1120), "size");
  const title = view === "household" ? "Household" : "Alphonse’s work";
  await until(() => nav(title) && document.querySelector(".agent-status .connected"), "navigation");
  observer.observe(document.body, {subtree: true, childList: true, characterData: true});
  nav(title).click();
  await until(() => has(first) && has(second), "initial projects");
  await log("visible", {width: innerWidth, height: innerHeight, markers: exposed()});
  if (mode === "watch" || mode === "poll") await idle();
  else if (mode === "combined") await combined();
  else await fault();
  await log("done", {history, navigations: performance.getEntriesByType("navigation").length});
}
start().catch(async error => {
  await capture("failure");
  await log("fail", {error: String(error), history, text: document.body.innerText.slice(0, 2000)});
});
