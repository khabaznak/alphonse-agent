// Static paused timer and sample reminders. Use ?bridge=1 for real controls.
export function timerFixture(method: string, params: unknown) {
  if (location.search.includes("offline")) throw Error("Disconnected");
  if (method === "owner_timer_list") return { cues: [], sessions: [{
    id:"fixture", revision:2, title:"Morning routine", status:"paused", phase_label:"Kitchen",
    phase_remaining_ms:300000, remaining_ms:1500000, duration_ms:2700000, next_label:"Laundry",
    round:1, repeats:2, missed_cues:0, uncertain_cues:0,
  }]};
  if (method === "owner_reminder_list") return { reminders: [{
    message:"Put out recycling", state:"pending", id:"abc", series_id:"xyz",
    weekdays:[0,2,4], local_time:"07:00", timezone:"America/Mexico_City", due_at:"2027-01-06T13:00:00Z",
  }]};
  if (method === "owner_reminder_take") return { reminder: null };
  throw Error("Read-only fixture");
}
