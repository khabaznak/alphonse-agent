// macOS only. No power management commands. The optional physical trial
// observes an operator-initiated sleep. The default stops only the fixture.
const { chromium } = require("playwright");
const { spawn } = require("node:child_process");
const { createInterface } = require("node:readline");
const { createHash } = require("node:crypto");
const fs = require("node:fs");
const assert = require("node:assert/strict");
const wait = ms => new Promise(resolve => setTimeout(resolve, ms));
const dir = process.argv[2];
const physical = process.argv[3] === "--observe";
assert(dir && (!process.argv[3] || physical));
fs.mkdirSync(dir);
const files = ["desktop/src/OwnerTimers.tsx", "desktop/src/OwnerReminders.tsx",
  "desktop/test-fixtures/skill-discovery.tsx", "alphonse/agent_v2/timed_sessions.py",
  "alphonse/agent_v2/owner_timers.py", "alphonse/agent_v2/owner_desktop_reminders.py",
  "alphonse/agent_v2/desktop_reminder_series.py"];
const hashes = () => Object.fromEntries(files.map(f =>
  [f, createHash("sha256").update(fs.readFileSync(f)).digest("hex")]));
const run = { mode: physical ? "operator" : "child_stop", hashes: hashes(), offers: [], cues: [], errors: [] };
const bridge = spawn(".venv/bin/python", [__dirname + "/bridge.py"], {
  env: { ...process.env, PYTHONPATH: "." }, stdio: ["pipe", "pipe", "inherit"]
});
const pending = [];
createInterface({ input: bridge.stdout }).on("line", line => {
  const { result, error } = JSON.parse(line);
  const request = pending.shift();
  if (error) request.reject(Error(error));
  else request.resolve(result);
});
bridge.on("exit", () => pending.splice(0).forEach(r => r.reject(Error("fixture exited"))));
function ipc(method, params = {}) {
  return new Promise((resolve, reject) => {
    pending.push({ resolve, reject });
    bridge.stdin.write(JSON.stringify({method, params}) + "\n");
  });
}
let browser;
async function observe() {
  browser = await chromium.launch({ channel: "chrome", headless: true });
  const page = await browser.newPage({ viewport: {width: 1280, height: 900}, timezoneId: "America/Mexico_City" });
  page.setDefaultTimeout(12000);
  page.on("pageerror", e => run.errors.push(e.message));
  await page.exposeFunction("timerBridge", async (method, params) => {
    const reply = await ipc(method, params);
    if (method === "owner_reminder_take" && reply.reminder)
      run.offers.push({ id: reply.reminder.id, at: Date.now() });
    if (reply.cues) run.cues.push(...reply.cues);
    return reply;
  });
  await page.addInitScript(() => {
    window.sounds = [];
    window.addEventListener("fixture-sound", e => window.sounds.push(e.detail));
  });
  await page.goto("http://127.0.0.1:14531/test-fixtures/timers.html?bridge=1");
  const button = name => page.getByRole("button", { name, exact: true });
  await button("Reminders & timers").click();
  const target = Math.ceil((Date.now() + (physical ? 60000 : 16000)) / 60000) * 60000;
  const local = new Intl.DateTimeFormat("en-GB", { timeZone: "America/Mexico_City",
    hour: "2-digit", minute: "2-digit", hourCycle: "h23" }).format(target);
  run.reminder = await ipc("owner_reminder_series_create", {
    message: "Check the seedlings", local_time: local, weekdays: [0,1,2,3,4,5,6], request_id: "a".repeat(32)
  });
  assert.equal(Date.parse(run.reminder.due_at), target);
  const ids = {};
  async function start(title, phases, repeats = 1) {
    const {session} = await ipc("owner_timer_start", { title, phases, repeats, request_id: title });
    ids[title] = session.id;
  }
  const phase = (label, duration_ms) => ({label, duration_ms});
  for (const [name, action] of [["Hold","pause"], ["Stopped","stop"]]) {
    await start(name, [phase(name, 30000)]);
    await ipc("owner_timer_control", { action, session_id: ids[name], request_id: action });
  }
  const step = physical ? 9000 : 1600;
  await start("Countdown", [phase("Tea", 4 * step)]);
  await start("Intervals", [phase("Work", 3 * step), phase("Rest", step)], 2);
  async function readback() {
    const records = {};
    for (const [name, session_id] of Object.entries(ids)) {
      records[name] = (await ipc("owner_timer_get", {session_id})).session;
      assert.equal(records[name].id, session_id);
    }
    return records;
  }
  for (const name of ["Countdown","Intervals","Hold"])
    await page.getByRole("article", {name,exact:true}).waitFor();
  run.before = await readback();
  assert.equal(run.before.Intervals.phase_index, 0);
  await button("Close reminders and timers").click();
  const before = await ipc("sample");
  console.log(run.mode, "Due UTC", new Date(target).toISOString());
  if (physical) {
    console.log("Ready for manual sleep. Wake 15 seconds after due or later.");
    const deadline = target + 180000;
    while (Date.now() < deadline) {
      await wait(1000);
      const now = await ipc("sample");
      if (now.kernel.waketime > before.wall_ms) break;
    }
  } else {
    // Stop the single child that owns both IPC and the engine. Pending
    // renderer calls remain queued until it is able to respond again.
    assert(bridge.kill("SIGSTOP"));
    try { await wait(Math.max(14500, target - Date.now() + 1300)); }
    finally { bridge.kill("SIGCONT"); }
  }
  const after = await ipc("sample");
  const {kernel: first, ...a} = before;
  const {kernel: last, ...b} = after;
  run.samples = [a,b];
  run.sleep = last.sleeptime > a.wall_ms && last.waketime > last.sleeptime ? last : null;
  run.after = await readback();
  const offer = page.locator(".owner-reminder-alert");
  await offer.waitFor();
  run.offerVisible = { text: await offer.innerText(), at: Date.now() };
  await page.screenshot({path: dir + "/offer.png"});
  await offer.getByRole("button", {name:"Dismiss", exact:true}).click();
  await button("Reminders & timers").click();
  await button("Dismiss update for Countdown").waitFor();
  await button("Dismiss update for Intervals").waitFor();
  await wait(5200); // include one additional reminder poll
  run.panel = await page.getByRole("dialog").innerText();
  await page.screenshot({path: dir + "/timers.png"});
  run.sounds = await page.evaluate(() => window.sounds);
  run.next = (await ipc("owner_reminder_list")).reminders;
  assert.equal(run.offers.length, 1);
  assert.equal(run.offers[0].id, run.reminder.id);
  assert(run.offers[0].at >= target);
  assert.equal(run.next.length, 1);
  assert.equal(run.next[0].series_id, run.reminder.series_id);
  assert.notEqual(run.next[0].id, run.reminder.id);
  assert.equal(Date.parse(run.next[0].due_at), target + 86400000);
  assert.equal(run.next[0].state, "pending");
  assert.equal(run.after.Hold.status, "paused");
  assert.equal(run.after.Stopped.status, "cancelled");
  for (const name of ["Hold","Stopped"]) assert.deepEqual(run.before[name], run.after[name]);
  for (const [name,count] of [["Countdown",1],["Intervals",4]]) {
    assert.equal(run.after[name].status, "elapsed");
    assert.equal(run.after[name].missed_cues, count);
    assert.equal(run.after[name].issued_cues + run.after[name].uncertain_cues, 0);
  }
  assert.equal(run.panel.match(/No final cue was shown here/g)?.length, 2);
  assert(!run.panel.includes("Stopped"));
  assert.equal(run.sounds.length + run.cues.length + run.errors.length, 0);
  assert.equal((await ipc("sample")).inference_calls, 0);
  assert.deepEqual(run.hashes, hashes());
  if (physical) {
    assert(run.sleep && run.sleep.sleeptime < target && run.sleep.waketime > target);
    for (const name of ["Countdown","Intervals"])
      assert(run.sleep.sleeptime < a.wall_ms + run.before[name].phase_remaining_ms);
  } else assert.equal(run.sleep, null);
  run.checks = "passed";
}
observe().catch(e => {
  console.error(e);
  run.checks = "failed";
  process.exitCode = 1;
}).finally(async () => {
  if (browser) await browser.close();
  bridge.stdin.end();
  fs.writeFileSync(dir + "/receipt.json", JSON.stringify(run,null,2) + "\n");
  console.log("Result", run.checks);
});
