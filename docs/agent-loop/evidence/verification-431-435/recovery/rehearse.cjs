// Two disposable owner daemons and one temporary browser profile. No real audio.
const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const { spawn } = require("node:child_process");
const { once } = require("node:events");
const { createHash, randomUUID } = require("node:crypto");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const readline = require("node:readline");

const baseline = process.argv.includes("--baseline");
const compact = process.argv.includes("--compact");
const viewport = compact ? {width:390, height:844} : {width:1280, height:900};
const name = (baseline ? "before-" : "after-") + viewport.width;
const output = process.env.DOJO_OUTPUT || __dirname;
const save = suffix => path.join(output, name + suffix);
const url = "http://127.0.0.1:14533/test-fixtures/timers.html?bridge=1";
const sleep = ms => new Promise(done => setTimeout(done, ms));
const id = () => randomUUID().replaceAll("-", "");
const profile = fs.mkdtempSync(path.join(os.tmpdir(), "dojo433-"));
const hashes = {};
for (const file of ["desktop/src/OwnerTimers.tsx", "desktop/src/App.tsx", "desktop/test-fixtures/skill-discovery.tsx",
                   "alphonse/agent_v2/owner_timers.py", "alphonse/agent_v2/timed_sessions.py",
                   "docs/agent-loop/evidence/skills-419-wave2/bridge.py"]) {
  hashes[file] = createHash("sha256").update(fs.readFileSync(file)).digest("hex");
}

function daemon() {
  const child = spawn(".venv/bin/python", ["docs/agent-loop/evidence/skills-419-wave2/bridge.py"],
    {env:{...process.env, PYTHONPATH:"."}, stdio:["pipe", "pipe", "inherit"]});
  const queue = [];
  readline.createInterface({input:child.stdout}).on("line", line => {
    const {error, result} = JSON.parse(line);
    const {resolve, reject} = queue.shift();
    if (error) reject(Error(error));
    else resolve(result);
  });
  return {
    ipc: (method, params = {}) => new Promise((resolve, reject) => {
      queue.push({resolve, reject});
      child.stdin.write(JSON.stringify({method, params}) + "\n");
    }),
    async close() {
      const exit = once(child, "exit");
      child.stdin.end();
      assert.equal((await exit)[0], 0);
    }
  };
}

const a = daemon(), b = daemon();
const start = async (bridge, title, duration_ms) => (await bridge.ipc("owner_timer_start",
  {request_id:id(), title, phases:[{label:title, duration_ms}]})).session;
const control = (session, action) => a.ipc("owner_timer_control",
  {request_id:id(), session_id:session.id, action});
const get = async session => {
  const {session:current} = await a.ipc("owner_timer_get", {session_id:session.id});
  const {id, title, status, issued_cues, missed_cues, remaining_ms} = current;
  return {id, title, status, issued_cues, missed_cues, remaining_ms};
};

let browser, page, interrupt, offline = false;
const record = {viewport, hashes, lookups:[], panels:{}, sounds:0, alerts:[], errors:[]};
const byButton = name => page.getByRole("button", {name, exact:true});
const card = name => page.getByRole("article", {name, exact:true});
const panel = () => page.getByRole("dialog");
const elapsed = title => byButton("Dismiss update for " + title);
const snapshot = async (state, capture=false) => {
  record.panels[state] = await panel().innerText();
  if (capture) await page.screenshot({path:save("-" + state + ".png")});
};

async function launch(bridge) {
  browser = await chromium.launchPersistentContext(profile, {channel:"chrome", headless:true, viewport});
  page = browser.pages()[0] || await browser.newPage();
  record.browser = browser.browser().version();
  page.setDefaultTimeout(8000);
  page.on("pageerror", error => record.errors.push(error.message));
  await page.exposeFunction("observed", text => text ? record.alerts.push(text) : record.sounds++);
  await page.addInitScript(() => {
    window.addEventListener("fixture-sound", () => window.observed(""));
    new MutationObserver(() => {
      const text = document.querySelector(".time-alert")?.innerText;
      if (text) window.observed(text);
    }).observe(document, {subtree:true, childList:true, characterData:true});
  });
  if (bridge === b) {
    await page.route("**/test-fixtures/skill-discovery.tsx*", async route => {
      const response = await route.fetch();
      const body = (await response.text()).replaceAll("fixture-owner", "alternate-owner");
      assert(body.includes("alternate-owner"));
      await route.fulfill({response, body});
    });
  }
  await page.exposeFunction("timerBridge", async (method, params) => {
    if (method === "owner_timer_list" && offline) throw Error("offline");
    const reply = await bridge.ipc(method, params);
    if (method === "owner_timer_get") {
      const dropped = interrupt === params.session_id;
      record.lookups.push({owner:bridge === a ? "original" : "alternate", id:params.session_id,
        status:reply.session.status, dropped});
      if (dropped) {
        interrupt = undefined;
        throw Error("simulated first readback loss");
      }
    }
    return reply;
  });
  await page.goto(url);
  await byButton("Reminders & timers").click();
}

async function run() {
  const paused = await start(a, "Paused tea", 600000);
  await control(paused, "pause");
  const cancelled = await start(a, "Cancelled pasta", 600000);
  const other = await start(b, "Other owner", 600000);
  await launch(a);
  await card(cancelled.title).waitFor();
  await card(paused.title).waitFor();
  const short = await start(a, "Closed timer", 3000);
  await card(short.title).waitFor();
  await snapshot("beforeClose");
  await browser.close();
  record.closed = await get(short);
  assert.equal(record.closed.status, "running");
  await control(cancelled, "stop");
  await sleep(record.closed.remaining_ms + 400);
  record.beforeReopen = await Promise.all([short, paused, cancelled].map(get));
  assert.deepEqual(record.beforeReopen.map(x => x.status), ["elapsed", "paused", "cancelled"]);

  await launch(b);
  await card(other.title).waitFor();
  await sleep(1300);
  await snapshot("alternate");
  assert(!record.lookups.length);
  assert.doesNotMatch(record.panels.alternate, /Closed timer|Paused tea|Cancelled pasta/);
  await browser.close();

  await launch(a);
  await card(paused.title).waitFor();
  if (baseline) await sleep(1500);
  else await elapsed(short.title).waitFor();
  await snapshot("reopened", true);
  assert.equal(await elapsed(short.title).count(), baseline ? 0 : 1);
  assert.doesNotMatch(record.panels.reopened, /Cancelled pasta|Other owner/);
  if (!baseline) await elapsed(short.title).click();
  await browser.close();

  await launch(a);
  await card(paused.title).waitFor();
  await sleep(1200);
  assert.equal(await elapsed(short.title).count(), 0);
  const away = await start(a, "Brief timer", 3000);
  await card(away.title).waitFor();
  // No polls at expiry. Intercept only the first GET after IPC succeeds.
  interrupt = away.id;
  const cdp = await page.context().newCDPSession(page);
  await cdp.send("Debugger.enable");
  const pausedEvent = new Promise(done => cdp.once("Debugger.paused", done));
  await cdp.send("Debugger.pause");
  await pausedEvent;
  record.atPause = await get(away);
  assert.equal(record.atPause.status, "running");
  await sleep(record.atPause.remaining_ms + 400);
  record.atResume = await get(away);
  assert.equal(record.atResume.status, "elapsed");
  await cdp.send("Debugger.resume");
  await page.getByText(/Could not verify/).waitFor();
  await snapshot("unknown", true);
  assert.equal(await elapsed(away.title).count(), 0);
  offline = true;
  await byButton("Close reminders and timers").click();
  await byButton("Reminders & timers").click();
  await byButton("Retry").waitFor();
  offline = false;
  await byButton("Retry").click();
  await card(paused.title).waitFor();
  if (baseline) await sleep(1500);
  else await elapsed(away.title).waitFor();
  await snapshot("reconnected", true);
  assert.equal(await elapsed(away.title).count(), baseline ? 0 : 1);
  assert.equal(record.lookups.filter(row => row.id === away.id).length, baseline ? 1 : 2);
  assert.equal(record.sounds, 0);
  assert.deepEqual(record.alerts, []);
  assert.deepEqual(record.errors, []);
  record.passed = true;
}

run().catch(error => {console.error(error); process.exitCode = 1;}).finally(async () => {
  await browser?.close();
  await Promise.all([a.close(), b.close()]);
  fs.rmSync(profile, {recursive:true});
  fs.writeFileSync(save(".json"), JSON.stringify(record, null, 2) + "\n");
  console.log(name, record.passed, record.lookups);
});
