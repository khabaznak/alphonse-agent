const glyphs = {
  chat: <path d="M21 11.5a8.4 8.4 0 0 1-.9 3.8 8.5 8.5 0 0 1-7.6 4.7 8.4 8.4 0 0 1-3.8-.9L3 21l1.9-5.7a8.4 8.4 0 0 1-.9-3.8 8.5 8.5 0 0 1 4.7-7.6 8.4 8.4 0 0 1 3.8-.9h.5a8.5 8.5 0 0 1 8 8z" />,
  home: <><path d="m3 10 9-7 9 7v10a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1z" /><path d="M9 21v-7h6v7" /></>,
  work: <><rect x="3" y="5" width="18" height="16" rx="2" /><path d="M8 5V3h8v2M3 11h18m-11 0v3h4v-3" /></>,
  left: <path d="m15 18-6-6 6-6" />,
  right: <path d="m9 18 6-6-6-6" />,
  arrow: <path d="M4 12h15m-6-6 6 6-6 6" />,
  close: <path d="m18 6-12 12M6 6l12 12" />,
  users: <><path d="M16 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2m18 0v-2a4 4 0 0 0-3-3.9" /><circle cx="10" cy="7" r="4" /><path d="M17 3.1a4 4 0 0 1 0 7.8" /></>,
  calendar: <><rect x="3" y="5" width="18" height="16" rx="2" /><path d="M16 3v4M8 3v4M3 10h18" /></>,
  repeat: <path d="m16 2 4 4-4 4M4 11V8a2 2 0 0 1 2-2h14M8 22l-4-4 4-4m12-1v3a2 2 0 0 1-2 2H4" />,
  target: <><circle cx="12" cy="12" r="9" /><circle cx="12" cy="12" r="5" /><circle cx="12" cy="12" r="1" /></>,
  inbox: <path d="M4 4h16l2 10v5a1 1 0 0 1-1 1H3a1 1 0 0 1-1-1v-5zm-2 10h6l2 2h4l2-2h6" />,
  pulse: <path d="M2 12h4l3-7 4 14 3-7h6" />,
  spark: <path d="M12 2 9.6 9.6 2 12l7.6 2.4L12 22l2.4-7.6L22 12l-7.6-2.4z" />,
  folder: <path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z" />,
  flag: <path d="M4 22V4m0 1c4-5 8 4 16-1v11c-8 5-12-4-16 1" />,
  help: <><circle cx="12" cy="12" r="9" /><path d="M9.1 9a3 3 0 1 1 5.1 2.1c-1.3.8-2.2 1.1-2.2 2.9m0 3h.01" /></>,
  check: <path d="m5 12 4 4L19 6" />,
};

export type WorkDashboardIconName = keyof typeof glyphs;

export const workDashboardKindIcons = {
  appointment: "calendar",
  recurring: "repeat",
  success: "target",
  dated: "flag",
  event: "pulse",
  ongoing: "inbox",
  adhoc: "spark",
  outcome: "folder",
  attention: "help",
  work: "work",
} as const satisfies Record<string, WorkDashboardIconName>;

export function WorkDashboardIcon({ name, className }: { name: WorkDashboardIconName; className?: string }) {
  return <svg className={className} width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor"
    strokeWidth={1.65} strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">{glyphs[name]}</svg>;
}
