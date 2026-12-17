// This alias wraps native invoke, recording resolution or rejection without
// forging a result. The original module is imported directly by file path.
import { invoke as native } from "desktop/node_modules/@tauri-apps/api/core.js";
export * from "desktop/node_modules/@tauri-apps/api/core.js";
window.playbacks = [];
export async function invoke(name, args, options) {
  if (name !== "play_alert_sound") return native(name, args, options);
  const event = {start: Date.now()};
  window.playbacks.push(event);
  try {
    return await native(name, args, options);
  } catch (error) {
    event.error = String(error);
    throw error;
  } finally {
    event.end = Date.now();
  }
}
