// A disposable bundled frontend. Keep the actual timer component, IPC and player.
import { createRoot } from "react-dom/client";
import { flushSync } from "react-dom";
import { OwnerTimers } from "desktop/src/OwnerTimers";
import { daemonRequest } from "desktop/src/api";

async function exercise() {
  const options = await daemonRequest("dojo_options");
  const root = createRoot(document.getElementById("root"));
  const cases = [
    ["muted", options.silent],
    ["silent", options.silent],
    ["invalid", options.invalid],
    ...(options.chime ? [["default", ""]] : []),
  ];
  for (const [title, soundFile] of cases) {
    const before = window.playbacks.length;
    flushSync(() => root.render(<OwnerTimers key={title} connected timezone="UTC"
      owner="fixture" preferences={{enabled:true, sound:title !== "muted", soundFile}} />));
    document.querySelector(".time-launch").click();
    const {session} = await daemonRequest("owner_timer_start", {
      title, request_id: crypto.randomUUID().replaceAll("-", ""),
      phases: [{label:title, duration_ms:1500}],
    });
    const ack = Date.now();
    const elapsed = () => document.querySelector(".time-alert")?.textContent.includes("Time elapsed");
    const failure = () => document.body.textContent.includes("Sound failed.");
    let visual;
    const observer = new MutationObserver(() => {
      if (!visual && elapsed()) visual = Date.now();
    });
    observer.observe(document.body, {childList:true, subtree:true, characterData:true});
    while (Date.now() - ack < 8000) {
      await new Promise(resolve => setTimeout(resolve, 50));
      const played = title === "muted" || window.playbacks[before]?.end;
      if (visual && played && (title !== "invalid" || failure())) break;
    }
    observer.disconnect();
    const final = await daemonRequest("owner_timer_get", {session_id:session.id});
    await daemonRequest("dojo_report", {
      title, ack, visual, failure:failure(), playbacks:window.playbacks.slice(before),
      state:final.session.status, issued:final.session.issued_cues, missed:final.session.missed_cues
    });
  }
  root.unmount();
  await daemonRequest("dojo_finish");
}
exercise().catch(error => daemonRequest("dojo_finish", {error: String(error)}));
