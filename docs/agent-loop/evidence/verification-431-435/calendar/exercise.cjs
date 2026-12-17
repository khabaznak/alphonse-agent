// From the repository root with the local Vite fixture running. See review.md.
const { chromium } = require("playwright");
const { spawn } = require("node:child_process");
const { once } = require("node:events");
const { createInterface } = require("node:readline");
const fs = require("node:fs");
const path = require("node:path");
const assert = require("node:assert/strict");
const out = process.argv[2];
const baseline = process.argv.includes("--baseline");
const url = "http://127.0.0.1:14535/test-fixtures/skill-discovery.html";

async function run(browser, viewport) {
  const sink = path.join(out, String(viewport.width));
  const child = spawn(".venv/bin/python", [path.join(__dirname, "bridge.py"), ...process.argv.slice(3)], {
    stdio: ["pipe", "pipe", "inherit"], env: { PYTHONPATH: ".:tests", PATH: process.env.PATH }
  });
  const ended = once(child, "exit");
  const pending = [];
  const errors = [];
  createInterface({ input: child.stdout }).on("line", line => {
    const msg = JSON.parse(line), request = pending.shift();
    if (msg.error) { errors.push(msg.error); request.reject(new Error(msg.error)); }
    else request.resolve(msg.result);
  });
  child.on("exit", () => pending.forEach(p => p.reject(new Error("fixture stopped"))));
  function call(method, values = {}) {
    return new Promise((resolve, reject) => {
      pending.push({ resolve, reject });
      child.stdin.write(JSON.stringify({ method, values }) + "\n");
    });
  }
  const start = Date.now();
  const context = await browser.newContext({ viewport, timezoneId: "America/Mexico_City" });
  const page = await context.newPage();
  const report = { viewport, browser: browser.version(), utc: new Date().toISOString(),
    states: [], turns: [] };
  const button = name => page.getByRole("button", { name, exact: typeof name === "string" });
  const shot = label => page.screenshot({ path: sink + "-" + label + ".png" });
  const detail = page.locator(".skill-calendar-setup");
  const text = label => page.getByText(label, {exact: true});
  page.setDefaultTimeout(4500);
  page.on("pageerror", e => errors.push(e.name));
  await page.exposeFunction("calendarDojo", call);
  await page.route("**/*", async route => {
    const target = new URL(route.request().url());
    if (target.origin !== new URL(url).origin) return route.abort();
    if (target.pathname !== "/test-fixtures/skill-discovery.tsx") return route.continue();
    const response = await route.fetch();
    const js = (await response.text()).replace('"fixture-owner"', '"owner"')
       .replace('if (command !== "daemon_request") return;',
           'if (command === "open_account_consent") return window.calendarDojo("consent",payload); ' +
           'if (command !== "daemon_request") return; ' +
           'if (["optional_management","desktop_conversation_history"].includes(payload.method)) ' +
           'return window.calendarDojo(payload.method,payload.params);');
    assert(js.includes("window.calendarDojo"));
    await route.fulfill({ response, body: js });
  });

  async function open(state, read, edit) {
    await page.goto(url);
    await button("Settings").click();
    await button("Skills & appearances").click();
    const card = button(/Family calendar.*Usage & Calendar setup/);
    await card.waitFor();
    await card.click();
    await text("Reading · " + read).waitFor();
    await text("Editing · " + edit).waitFor();
    await detail.scrollIntoViewIfNeeded();
    const rect = await detail.boundingBox();
    assert(rect.x >= 0 && rect.x + rect.width <= viewport.width);
    const setup = await detail.innerText();
    assert(!setup.includes("@") && setup.includes("saved settings"));
    report.states.push({ state, read, edit });
    await shot(state);
  }

  async function grant(edit) {
    const op = edit ? "edits" : "access";
    await button("Open Google Calendar " + (edit ? "editing" : "settings")).click();
    await text("Connect an account").click();
    await page.getByLabel("Account label").fill(edit ? "Calendar changes" : "Family schedule");
    await shot(edit ? "edit-settings" : "read-settings");
    await button("Continue to Google").click();
    await button("Manage access").click();
    if (edit) await text("Each event edit requires your approval in the private Desktop conversation.").waitFor();
    await page.getByLabel("Exact calendar ID").fill("family@group.calendar.google.com");
    const until = new Date(Date.now() + 86400000).toISOString().slice(0,10);
    await page.getByLabel("Access expires (local time)").fill(until + "T14:15");
    await button("Authorize calendar " + op).click();
    await page.getByLabel("Exact calendar ID").waitFor({ state: "detached" });
  }

  try {
    await open("fresh", "Connect account", "Connect account");
    report.turns.push(await call("ask", {authorized: false}));
    if (!baseline) {
      await page.goto(url);
      await page.getByText(/No pude consultar tu calendario/).waitFor();
      await shot("first-reply");
      await open("first-return", "Connect account", "Connect account");
    }
    await grant(false);
    report.turns.push(await call("ask", {authorized: true}));
    await page.goto(url);
    const title = text("Synthetic pottery handoff");
    await title.waitFor();
    if (!baseline) {
      await text("Agenda del 01/12/2026").waitFor();
      await text("Todo el día").waitFor();
    }
    await title.scrollIntoViewIfNeeded();
    await shot("events");
    report.verified_card_shown = true;
    report.readOnly = await call("deny_edit");
    await open("read", "Access granted", "Connect account");
    await grant(true);
    await open("both", "Access granted", "Grant saved · Account match unverified");
    report.review = await call("review");
    await page.goto(url);
    await button("Approve and update").waitFor();
    await text("Workshop A").waitFor();
    await text("Workshop B").waitFor();
    await shot("review");
    await button("Dismiss").click();
    await text("Calendar edit dismissed.").waitFor();
    report.review.dismissed = true;
    await call("revoke", { operation: "calendar_write" });
    await open("edit-revoked", "Access granted", "Grant access");
    await call("revoke", { operation: "calendar_read" });
    await open("revoked", "Grant access", "Grant access");
    report.turns.push(await call("ask", {authorized: false}));
    await page.goto(url);
    const guidance = page.getByText(baseline ? /Connect Google Calendar in Settings/ : /No pude consultar tu calendario/);
    await guidance.last().waitFor();
    assert.equal(await guidance.count(), 2);
    assert.equal(await title.count(), 0);
    await shot("after-revocation");
    report.verified_card_withheld = true;
    report.provider = await call("summary");
    assert.deepEqual(errors, []);
    report.elapsed_ms = Date.now() - start;
    fs.writeFileSync(sink + ".json", JSON.stringify(report, null, 2) + "\n");
    console.log(viewport.width, "passed", report.elapsed_ms, "ms");
  } catch (error) {
    console.error((await page.locator("body").innerText()).slice(-1100), errors);
    throw error;
  } finally {
    await context.close();
    child.stdin.end();
    assert.equal((await ended)[0], 0);
  }
}

(async () => {
  fs.mkdirSync(out, {recursive: true});
  const browser = await chromium.launch({ channel: "chrome", headless: true });
  try {
    await run(browser, { width: 1280, height: 900 });
    await run(browser, { width: 390, height: 844 });
  } finally { await browser.close(); }
})().catch(e => { console.error(e); process.exitCode = 1; });
