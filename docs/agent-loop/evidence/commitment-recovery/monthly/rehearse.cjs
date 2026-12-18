// Run from repo root with the synthetic timer fixture served by Vite on port 14441.
const assert = require("node:assert/strict");
const { spawn } = require("node:child_process");
const { createInterface } = require("node:readline");
const fs = require("node:fs");
const { chromium } = require("playwright");
const dir = process.argv[2];
assert(dir);
fs.mkdirSync(dir, { recursive: true });
const bridge = spawn(".venv/bin/python", [__dirname + "/../../verification-431-435/sleep/bridge.py"], {
  env: { ...process.env, PYTHONPATH: "." }, stdio: ["pipe", "pipe", "inherit"]
});
const pending = [];
createInterface({input: bridge.stdout}).on("line", line => {
  const {result, error} = JSON.parse(line);
  const request = pending.shift();
  if (error) request.reject(Error(error));
  else request.resolve(result);
});
bridge.on("exit", () => pending.splice(0).forEach(item => item.reject(Error("fixture exited"))));
function ipc(method, params = {}) {
  return new Promise((resolve, reject) => {
    pending.push({resolve, reject});
    bridge.stdin.write(JSON.stringify({method, params}) + "\n");
  });
}

let browser;
async function exercise(viewport) {
  const page = await browser.newPage({ viewport, timezoneId: "America/Mexico_City", locale: "en-US" });
  page.setDefaultTimeout(7500);
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  page.on("dialog", dialog => dialog.accept());
  await page.exposeFunction("timerBridge", ipc);
  await page.goto("http://127.0.0.1:14441/test-fixtures/timers.html?bridge=1");
  const button = name => page.getByRole("button", { name, exact: true });
  const capture = async name => {
    const panel = page.locator(".time-panel");
    assert(await panel.evaluate(el => el.scrollWidth <= el.clientWidth));
    await page.screenshot({path: dir + "/" + viewport.width + "-" + name + ".png"});
  };
  await button("Reminders & timers").click();
  await button("Reminders").click();
  await button("New reminder").click();
  await page.getByLabel("Message", { exact: true }).fill("Check the water filter");
  await page.getByRole("combobox", { name: "Repeat" }).selectOption("monthly");
  assert(await button("Save series").isDisabled());
  const day = page.getByRole("combobox", { name: "Day of month" });
  await day.selectOption("31");
  await page.getByText("Months without day 31", {exact: false}).waitFor();
  await page.getByText(/Next on Desktop/).waitFor();
  await capture("preview");
  await button("Save series").click();
  await page.getByText(/Day 31 of every month/).waitFor();
  const [first] = (await ipc("owner_reminder_list")).reminders;
  assert.equal(first.month_day, 31);
  assert.equal(first.local_time, "07:00");
  assert.equal(first.timezone, "America/Mexico_City");
  await page.reload();
  await button("Reminders & timers").click();
  await button("Reminders").click();
  await button("Edit series").click();
  await day.selectOption("-1");
  await page.getByLabel(/Time · America/).fill("09:15");
  await page.getByText(/Next on Desktop/).waitFor();
  await capture("edit");
  await button("Save series").click();
  await page.getByText(/Last day of every month/).waitFor();
  await capture("saved");
  const [next] = (await ipc("owner_reminder_list")).reminders;
  assert.equal(next.series_id, first.series_id);
  assert.notEqual(next.id, first.id);
  assert.equal(next.month_day, -1);
  assert.equal(next.local_time, "09:15");
  await button("Cancel series").click();
  await page.getByText("No upcoming Desktop reminders.").waitFor();
  assert.deepEqual((await ipc("owner_reminder_list")).reminders, []);
  await capture("cancelled");
  assert.deepEqual(errors, []);
  console.log(JSON.stringify({ viewport, first: first.due_at, edited: next.due_at, open: 0, errors }));
  await page.close();
}
(async () => {
  try {
    browser = await chromium.launch({channel: "chrome", headless: true});
    console.log(browser.version());
    await exercise({width: 1280, height: 900});
    await exercise({width: 390, height: 760});
  } catch (error) {
    console.error(await browser?.contexts()[0]?.pages()[0]?.locator(".time-panel").ariaSnapshot());
    throw error;
  } finally {
    await browser?.close();
    bridge.stdin.end();
  }
})().catch(error => {console.error(error); process.exitCode = 1;});
