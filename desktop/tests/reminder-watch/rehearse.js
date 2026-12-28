// Imported before the actual Desktop entry point in the disposable copy only.
import { invoke } from "@tauri-apps/api/core";

localStorage.setItem("alphonse.desktop.atHand.v1.dojo-reminders", JSON.stringify({
  open: true, widgets: [{ id: "reminders", kind: "reminders", mode: "pinned" }], dismissed: [],
}));

const log = (op, values = {}) => invoke("daemon_request", {method: "dojo_observation", params: {op, ...values}});
const pause = ms => new Promise(resolve => setTimeout(resolve, ms));
const capture = async name => {
  await pause(100);
  await invoke("dojo_capture", {name});
  await pause(250);
};
const widget = () => document.querySelector(".reminder-widget");
const rows = () => [...document.querySelectorAll(".reminder-widget li strong")].map(node => node.innerText);
const present = name => rows().includes(name);
const first = "Water the seedlings", second = "Check the oven", restored = "Restored plan";
const check = (condition, message) => { if (!condition) throw new Error(message); };
async function until(ready, label, timeout = 5000) {
  const start = performance.now();
  while (!ready()) {
    check(performance.now() - start < timeout, "Timed out waiting for " + label);
    await pause(15);
  }
}
// Let other applications keep the real keyboard. Schedule the visibility
// and focus events in this WebView instead of depending on macOS activation.
let hidden = false, focused = true;
const realFocus = document.hasFocus.bind(document);
Object.defineProperties(document, {
  hidden: {get: () => hidden},
  hasFocus: {value: () => focused},
});
for (const key of ["focus", "blur", "pagehide", "pageshow", "visibilitychange"]) {
  (key === "visibilitychange" ? document : window).addEventListener(key, event => {
    if (event.isTrusted && ["blur", "focus", "visibilitychange"].includes(key)) {
      event.stopImmediatePropagation();
    }
    void log("event", { key, hidden, focused, nativeFocus: realFocus(), trusted: event.isTrusted });
  });
}
const history = [];
new MutationObserver(() => {
  const state = rows().join(" | ");
  if (state !== history.at(-1)) history.push(state);
}).observe(document.documentElement, {subtree: true, childList: true, characterData: true});

async function cue(phase, expected) {
  const alert = () => document.querySelector(".owner-reminder-alert");
  await log("cue", {phase});
  await until(() => alert()?.innerText.includes("Collect parcel"), "reminder delivery", 6500);
  await capture(phase);
  alert().querySelector("button").click();
  await until(() => !alert(), "dismissal");
  const result = await log("dismissed", {phase});
  check(result.cues === expected && result.acks === expected, "Delivery or acknowledgment count changed");
}

async function compare(mode) {
  const card = widget(), row = card.querySelector("li"), button = row.querySelector("button");
  const drawer = document.querySelector(".at-hand-cards"), body = card.closest(".widget-body");
  button.focus();
  await capture("loaded");
  const sample = () => ({
    rows: rows(), timer: row.querySelector("[role=timer]").innerText,
    focused: document.activeElement === button, control: button.innerText,
    top: row.getBoundingClientRect().top, left: row.getBoundingClientRect().left,
    cardScroll: body.scrollTop, drawerScroll: drawer.scrollTop, windowScroll: scrollY,
    connected: card === widget() && row.isConnected && button.isConnected,
  });
  const initial = sample();
  check(initial.focused && initial.rows.length === 2, "Could not focus first row");
  const violations = new Set();
  function verify() {
    const current = sample();
    for (const key of ["focused", "connected", "top", "left", "cardScroll", "drawerScroll", "windowScroll"]) {
      if (current[key] !== initial[key]) violations.add(key);
    }
  }
  const observer = new MutationObserver(verify);
  observer.observe(document.body, {subtree: true, childList: true, characterData: true});
  button.addEventListener("blur", verify);
  const baseline = await log("baseline", initial);
  await pause(16500);
  const idle = await log("idle", sample());
  check(initial.timer !== sample().timer, "Countdown stalled");
  check(idle.oldReads - baseline.oldReads === (mode === "poll" ? 3 : 0), "Unexpected idle polling");
  check(idle.watchReads === baseline.watchReads, "Unexpected idle snapshot");
  await log("cancel");
  await until(() => present(first) && !present(second), "cancellation", 6000);
  verify();
  await log("cancelled", {...sample(), violations: [...violations]});
  await capture("cancelled");
  if (mode === "watch") {
    await log("silent");
    await until(() => present("Put out bread"), "heartbeat repair", 4000);
    const before = await log("repaired", sample());
    await log("burst");
    await until(() => present("Wash dishes"), "burst repair");
    await pause(300);
    const after = await log("coalesced", sample());
    check(after.watchReads === before.watchReads + 2, "Burst should need two reads");
  }
  observer.disconnect();
  button.removeEventListener("blur", verify);
  check(!violations.size, "Unstable row: " + [...violations].join(", "));
  await cue("open-cue", 1);
  await until(() => present(first), "refresh after dismissal");
  document.querySelector('[aria-label="Close At hand"]').click();
  await until(() => !widget(), "unmounted drawer");
  await pause(500);
  const closed = await log("closed");
  await cue("closed-cue", 2);
  await pause(5500);
  const end = await log("closedIdle");
  check(!end.peers && end.watchReads === closed.watchReads && end.oldReads === closed.oldReads, "Still reading when closed");
}

async function cancelLocally(mode) {
  const action = text => [...widget().querySelectorAll("button")].find(b => b.textContent === text);
  async function click(label) {
    await until(() => action(label), label);
    action(label).focus();
    action(label).click();
  }
  await click("Cancel alert");
  await until(() => action("Keep"), "confirmation");
  await capture("confirmation");
  await click("Keep");
  await until(() => action("Cancel alert"), "kept");
  const kept = await log("kept", {rows: rows()});
  check(!kept.cancellations && present(second), "Keep cancelled the alert");
  await click("Cancel alert");
  const violations = [];
  const monitor = new MutationObserver(() => {
    const cancel = action("Cancel alert");
    if (cancel && !cancel.disabled && cancel.getAttribute("aria-disabled") !== "true") {
      violations.push(widget().innerText);
    }
  });
  await until(() => action("Yes, cancel"), "confirmation");
  if (mode === "receipt") {
    await click("Yes, cancel");
    await until(() => present(restored), "restored before receipt");
    await capture("before-receipt");
    const offset = history.length;
    await pause(1500);
    await capture("after-receipt");
    const after = await log("afterReceipt", {rows: rows(), text: widget().innerText});
    check(after.cancellations === 1 && present(restored)
      && history.slice(offset).every(state => state.includes(restored)), "Late receipt hid restored item");
    return;
  }
  monitor.observe(widget(), {subtree: true, childList: true, attributes: true});
  await click("Yes, cancel");
  await until(() => widget()?.innerText.includes("cancelled"), "confirmed cancellation");
  await capture("confirmed");
  await until(() => present(first) && !present(second), "cancelled row removed");
  await pause(1200);
  await capture("settled");
  monitor.disconnect();
  const done = await log("settled", {rows: rows(), violations});
  check(!violations.length && done.cancellations === 1 && !present(second), "Stale cancellation action");
}

async function start() {
  const {mode, compact} = await log("boot");
  if (compact) await capture("compact");
  await until(() => innerWidth === (compact ? 760 : 1120), "window size");
  await until(() => widget(), "At hand");
  await pause(500);
  await until(() => present(first), first);
  await log("visible", {width: innerWidth, height: innerHeight, rows: rows(),
    navigationCount: performance.getEntriesByType("navigation").length, history});
  if (mode === "watch" || mode === "poll") {
    await compare(mode);
  } else if (mode === "local" || mode === "receipt") {
    await cancelLocally(mode);
  } else if (mode === "race") {
    check(!history.some(value => value.includes(second)), "Rendered stale cancellation control");
    await capture("race");
  } else if (mode === "privacy") {
    focused = false;
    window.dispatchEvent(new Event("blur"));
    await until(() => !rows().length, "blur clear");
    const blurred = await log("blurred");
    hidden = true;
    document.dispatchEvent(new Event("visibilitychange", {bubbles: true}));
    await pause(250);
    hidden = false;
    document.dispatchEvent(new Event("visibilitychange", {bubbles: true}));
    window.dispatchEvent(new Event("pageshow"));
    await capture("blurred");
    const covered = await log("covered", {rows: rows()});
    check(!rows().length && !covered.peers && covered.watchReads === blurred.watchReads, "Read while blurred");
    focused = true;
    window.dispatchEvent(new Event("focus"));
    await until(() => present(second), "refocus");
    await capture("refocused");
  } else if (mode === "retry") {
    await log("interrupt");
    await until(() => !rows().length, "temporary privacy clear");
    await until(() => present(first) && rows().length === 1, "snapshot retry", 4500);
    await log("retried", {rows: rows()});
    await capture("retried");
  } else if (mode === "wake") {
    window.dispatchEvent(new Event("pagehide"));
    await until(() => !rows().length, "privacy clear");
    await log("suspended");
    await log("cancel");
    await log("restart");
    window.dispatchEvent(new Event("pageshow"));
    await until(() => present(first) && rows().length === 1, "recovery after wake");
    await log("awake", {rows: rows()});
    await capture("awake");
  } else {
    await capture("loaded");
    await log("interrupt");
    if (mode === "deny" || mode === "expiry") {
      await until(() => widget()?.querySelector('[role=alert]') && !rows().length, "denial");
      await capture("denied");
      await pause(5200);
      const result = await log("withheld", {rows: rows()});
      check(!rows().length && !result.oldReads && result.denied, "Denial did not hold");
    } else {
      await until(() => present(restored), "replacement snapshot");
      await log("replacement", {rows: rows()});
      await pause(1400);
      const late = await log("late", {rows: rows()});
      check(present(restored), "Late read won");
      check(late.oldReads === (mode === "rollback" ? 1 : 0), "Wrong recovery path");
      await capture("restored");
    }
  }
  await log("done", {history, navigationCount: performance.getEntriesByType("navigation").length});
}

start().catch(async error => {
  await capture("failure");
  await log("fail", {error: String(error), text: widget()?.innerText, history});
});
