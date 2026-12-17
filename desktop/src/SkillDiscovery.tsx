import { useEffect, useState } from "react";
import { daemonRequest } from "./api";
import { isGrantCurrent, isOwnerCalendarEditGrant, isOwnerReadGrant, type Catalog } from "./integrationManagement";

type Starter = { title: string; example: string; available: string; scope: string };
const starters: Record<string, Starter> = {
  "skill:family-calendar": {
    title: "Family calendar",
    example: "Show me tomorrow’s appointments.",
    available: "Check Calendar access",
    scope: "View events or prepare an edit to an existing event. Review and approve each change in your private Desktop conversation. Changing an event doesn’t reschedule an appointment with the provider.",
  },
  "skill:family-coordination": {
    title: "Family coordination",
    example: "Help me cover school pickup on Friday. Sam might be available.",
    available: "Ready to plan",
    scope: "Compare the times you provide, spot conflicts and draft a handoff. Check who can pick up before relying on the plan.",
  },
  "skill:home-care": {
    title: "Home care",
    example: "The washer leaked during rinsing. Help me prepare for the technician.",
    available: "Ready to plan",
    scope: "Prepare a maintenance checklist or a brief for a service visit. Booking a technician takes a separate step.",
  },
  "skill:household-administration": {
    title: "Household administration",
    example: "These bills have the same invoice number but different totals. What should I ask?",
    available: "Ready to review",
    scope: "Compare amounts and deadlines from details you provide. Reviewing a bill leaves it unpaid.",
  },
  "skill:meals-groceries": {
    title: "Meals & groceries",
    example: "Plan two quick dinners for four and make a shopping list. We have rice.",
    available: "Ready to plan",
    scope: "Turn serving counts, preferences and pantry details into a menu and quantities to buy. Ordering groceries takes a separate step.",
  },
  "skill:project-management": {
    title: "Project management",
    example: "Break our move into steps and tell me how to check each one.",
    available: "Ready to plan",
    scope: "Draft a plan or compare progress with the goals you share. A draft leaves your saved project unchanged.",
  },
  "skill:skill-authoring": {
    title: "Skill authoring",
    example: "Draft a reusable pet-sitter handoff and suggest a way to test it.",
    available: "Ready to draft",
    scope: "Review a draft in Conversation. To install a skill for the household, an administrator uses Manage packages. Keep personal details out of reusable instructions.",
  },
};

// Only the daemon can distinguish shipped guidance from a household override.
export function starterGuide(skill: { id: string; bundled?: boolean }) {
  return skill.bundled && Object.hasOwn(starters, skill.id) ? starters[skill.id] : undefined;
}

export type CalendarCapability = "calendar_read" | "calendar_write";
export type OpenCalendar = (capability: CalendarCapability) => void;
type Access = { read: string; edit: string; summary: string };

function ownerGrants(catalog: Catalog, capability: CalendarCapability) {
  return catalog.grants.filter(grant => capability === "calendar_read"
    ? isOwnerReadGrant(catalog, grant, capability) : isOwnerCalendarEditGrant(catalog, grant));
}

function grantStatus(catalog: Catalog, capability: CalendarCapability) {
  if (!catalog.providers.some(item => item.provider === "google" && item.capabilities.includes(capability))) return "Provider setup needed";
  const read = capability === "calendar_read";
  const grants = ownerGrants(catalog, capability);
  const current = grants.filter(isGrantCurrent);
  const connections = catalog.connections.filter(account => account.provider === "google" && account.capabilities.includes(capability));
  if (current.length > 1) return "Review multiple grants";
  if (!connections.length) return "Connect account";
  if (!current.length && grants.length) return "Grant expired";
  const account = current.length ? connections.find(item => item.connection_id === current[0].connection_id) : connections[0];
  if (!account || account.status !== "connected" || account.credential_health !== "available"
    || account.credential_deletion_pending || account.revocation_pending
    || !(account.access_token_status === "current" || (!read && account.access_token_status === "refresh_required"))) return "Check connection";
  return current.length ? "Access granted" : "Grant access";
}

export function calendarAccess(catalog: Catalog | null, user: string): Access {
  if (!catalog?.owner_google_setup_only || catalog.actor_user_id !== user) {
    return { read: "Unknown", edit: "Unknown", summary: "Settings unavailable" };
  }
  const read = grantStatus(catalog, "calendar_read");
  const edit = grantStatus(catalog, "calendar_write");
  if (read === "Access granted" && edit === "Access granted") {
    // Read and editing use separate connections. The catalog omits provider identity.
    const readCalendar = ownerGrants(catalog, "calendar_read").find(isGrantCurrent)?.resources[0];
    const editCalendar = ownerGrants(catalog, "calendar_write").find(isGrantCurrent)?.resources[0];
    if (!readCalendar || readCalendar !== editCalendar) {
      return { read, edit: "Different calendar selected", summary: "Review calendar choices" };
    }
    return { read, edit: "Grant saved · Account match unverified", summary: "Read & edit grants saved" };
  }
  const summary = read === "Access granted" ? "Read access only"
    : read === "Connect account" ? "Set up Calendar" : read;
  return { read, edit, summary };
}

export function useCalendarAccess(user: string, active: boolean) {
  const [state, setState] = useState<{ actor: string; access: Access }>();
  useEffect(() => {
    if (!active) { setState(undefined); return; }
    let revision = 0;
    async function refresh() {
      const ticket = ++revision;
      // Read saved settings only. Avoid broadcasting a configuration change to Agenda.
      const catalog = await daemonRequest<Catalog>("optional_management", { action: "catalog", values: {} }).catch(() => null);
      if (ticket === revision) setState({ actor: user, access: calendarAccess(catalog, user) });
    }
    void refresh();
    const timer = window.setInterval(refresh, 15000);
    window.addEventListener("focus", refresh);
    return () => { ++revision; window.clearInterval(timer); window.removeEventListener("focus", refresh); };
  }, [user, active]);
  return active && state?.actor === user ? state.access : undefined;
}

export function CalendarSetup({ user, active, onOpen }: {user: string; active: boolean; onOpen?: OpenCalendar}) {
  const access = useCalendarAccess(user, active);
  return <section className="skill-calendar-setup">
    <h2>Google Calendar access</h2>
    <p>Use Settings → Integrations to connect your account. Grant access to the same calendar separately for reading and editing.</p>
    <div><span>Reading · {access?.read ?? "Checking…"}</span>
      {onOpen && <button type="button" onClick={() => onOpen("calendar_read")}>Open Google Calendar settings</button>}</div>
    <div><span>Editing · {access?.edit ?? "Checking…"}</span>
      {onOpen && <button type="button" onClick={() => onOpen("calendar_write")}>Open Google Calendar editing</button>}</div>
    <small>Based on your saved settings. Alphonse checks live access when you ask.</small>
  </section>;
}
