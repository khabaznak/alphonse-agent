import { useIntegrationRecovery } from "./useIntegrationRecovery";
import { INTEGRATION_AUTHORITY_CHANGED, type DiagnosticSettingsTarget } from "./integrationDiagnostic";
import { draftQuestionAboutRequest, quotedRequestText } from "./conversationFollowup";
import { FailedReferenceNotice } from "./FailedReferenceNotice";
import { TelegramImageSettings } from "./TelegramImageSettings";
import { MediaToolsSettingsSection, useConversationMedia } from "./ConversationMedia";
import { ReadingOwner, VoicePreference, stopReading } from "./ReadAloud";
import { ConversationComposer } from "./ConversationComposer";
import { ConversationSuggestion } from "./ConversationSuggestion";
import { draftTaskChanged, readConversationSendMode, writeConversationSendMode, type ConversationSendMode, type DraftTask } from "./conversationSendMode";
import { CalendarSetup, starterGuide, useCalendarAccess, type CalendarCapability, type OpenCalendar } from "./SkillDiscovery";
import { SkillFileTree } from "./SkillFileTree";
import { IntegrationIcon } from "./IntegrationIcon";
import { IntegrationsHeading, McpIntegrations, McpStatus, type McpServer, type McpSetupRequest } from "./McpIntegrations";
import { OptionalAccounts, ProjectCheckPanel, CheckAgenda } from "./OptionalIntegrations";
import { appendWidgetDraft, CoordinationList, type CoordinationData } from "./CoordinationWidgets";
import { authorizedWidgets, type WidgetContext } from "./widgetContext";
import { WorkDashboard, type DashboardDestination, type DashboardQuestion } from "./WorkDashboard";
import { useCommitments, scheduleReviewStatus, type Commitment } from "./CommitmentReview";
import { WorkDashboardIcon } from "./WorkDashboardIcon";
import { ownerInitials, statusName } from "./workDashboardData";
import { CalendarApprovalCard, CalendarEditReviews, useCalendarApprovalHistory, type CalendarApproval } from "./CalendarEditReviews";
import { confirmedScheduleMutation } from "./scheduleMutation";
import { SkillMascot, SkillAppearanceSettings, SkillAppearancePreview, MascotImage } from "./SkillMascot";
import { BASE_CONTEXT, type AppearanceContext, type SkillAppearance } from "./skillAppearances";
import { HouseholdWorkspace } from "./HouseholdWorkspace";
import { HouseholdProfileSettings } from "./HouseholdProfileSettings";
import { HouseholdPeopleSettings, MemberPreferencesSettings } from "./HouseholdPeopleSettings";
import { ConversationTimelineEntry } from "./ConversationTimelineEntry";
import { decodePartialReport, decodeScheduleNotice, readConversationFailures, saveConversationFailures, type ConversationFailureRecord } from "./conversationFailures";
import { ConversationActivity } from "./ConversationActivity";
import { WorkOverview } from "./WorkOverview";
import { ProjectActivityDialog } from "./ProjectActivityDialog";
import { TaskProgressBubble } from "./TaskProgressBubble";
import { AtHandDrawer, useAtHand } from "./AtHandDrawer";
import { WIDGET_CATALOG, type DrawerState, type DrawerAction } from "./atHandState";
import { FormEvent, KeyboardEvent, memo, ReactNode, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { ArrowUp, Plus, Search, X, CalendarClock, Bell, ChevronLeft, ChevronRight, FolderKanban, FolderOpen, Settings, UsersRound, Sparkles, MessageCircle, House, BriefcaseBusiness, PanelRightClose, PanelRightOpen, Palette, Wrench, Plug, Brain, Gauge, FileText, SlidersHorizontal } from "lucide-react";
import { open as openFileDialog } from "@tauri-apps/plugin-dialog";
import { getCurrentWindow } from "@tauri-apps/api/window";
import { onAction } from "@tauri-apps/plugin-notification";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { daemonRequest, ensureDaemon, playAlertSound, showInFinder, stopDaemon } from "./api";
import { TrustedLocalBashSettings } from "./TrustedLocalBashSettings";
import { ModelSettingsSection } from "./ModelSettingsSection";
import { FailedReferenceUnavailableError, PendingQuestionUnavailableError, OwnerConversation, OwnerQuestionUnavailableError, OwnerRequestFailed, ownerAcceptedAt, ownerActionLimitCopy, ownerBusyFor, ownerUnavailableMessage, parseOwnerActionLimit, type OwnerCapability } from "./ownerConversation";
import { abandonOwnerRequest, decodeOwnerDeferral, listOwnerRecovery, sameOwnerDeferral, stopOwnerReadback, type OwnerDeferral, type OwnerRecoveryItem } from "./ownerRecovery";
import { focusOwnerRecovery, OwnerRequestRecovery, ReminderDeliveryNotice } from "./OwnerRecoveryPanel";
import { ownerReadbackCopy } from "./ownerReadbackCopy";
import { MoonStar } from "lucide-react";
import { DreamSettings, DreamSuggestions, dreamAction } from "./Dreaming";
import { OwnerContinuation } from "./OwnerContinuation";
import { OwnerGmailApprovals } from "./OwnerGmailApprovals";
import { OwnerContinuationSettings } from "./OwnerContinuationSettings";
import { OwnerConversationRecoveryNotice } from "./OwnerConversationRecoveryNotice";
import type { OwnerFollowup } from "./OwnerFollowups";
import { OwnerComposerMessages } from "./OwnerComposerMessages";
import { useOwnerComposerDrafts } from "./useOwnerComposerDrafts";
import type { OwnerSteer } from "./OwnerSteering";
import { OwnerTimers } from "./OwnerTimers";
import { OwnerReminders } from "./OwnerReminders";
import { OwnerScheduledResults } from "./OwnerScheduledResults";
import { LegacyMigrationPreview } from "./LegacyMigrationPreview";
import { OwnerQuestionSelector } from "./OwnerQuestionSelector";
import { dismissOwnerQuestion, listOwnerQuestions, type OwnerQuestion } from "./ownerQuestions";
import { SKILL_NAME_MAX_LENGTH, SKILL_DESCRIPTION_MAX_LENGTH, skillTextLength, limitSkillText } from "./skillFormat";
import { DESKTOP_COMMANDS, matchingCommands } from "./commands";
import { desktopHistoryMessages, mergeFreshConversationHistory, refreshCheckedConversationHistory, type HistoryResponse } from "./conversationHistory";
import { projectTaskProgress } from "./taskProgress";
import { buildConversationTimeline } from "./conversationTimeline";
import { useConversationScroll } from "./useConversationScroll";
import { A2uiSurfaceView, DESKTOP_CATALOG_ID, type A2uiSurface } from "./a2ui";
import { followDesktopStyle, readDesktopStyle, saveDesktopStyle, type DesktopStyle } from "./desktopStyle";
import { desktopDiagnosticBehavior, type DesktopDiagnosticMode } from "./diagnosticMode";
import { createDesktopNotifier, DESKTOP_NOTIFICATION_PREFERENCES_KEY, notificationForCompletion, notificationForQuestion, readDesktopNotificationPreferences, type DesktopNotificationPreferences } from "./desktopNotifications";
import { readDismissedScheduledSurfaces, rememberDismissedScheduledSurface, withoutDismissedSurfaces, withoutSurface } from "./dismissedSurfaces";
import { avatarState, avatarStateLabel, capdActivityLabel, canOpenSettingsSection, isCurrentDesktopAdmin, type Workspace, SETTINGS_SECTIONS } from "./layoutState";
import { useDesktopSession } from "./desktopSession";
import { useConversationViews } from "./conversationViews";
import { activityStopped, type ActivitySnapshot } from "./activitySnapshot";
import { DesktopPollCycle, pollForKnownUser, reconcileQuestionSurfaces, reuseQuestions, withoutTaskProgressSurfaces } from "./pollState";
import { appendQueueSample, type QueueSample } from "./queueHistory";
import type { ActivityEvent, ChatMessage, CodeModeSettings, MemorySettings, Project, Question, SystemOneSettings, WebToolsSettings } from "./types";

type Modal = "onboarding" | null;
type SettingsTab = (typeof SETTINGS_SECTIONS)[number][0];
type ManagedProject = Project & { owner?: { display_name?: string; user_id?: string } | null };
type PollResponse = {
  mascot?: AppearanceContext;
  widget_context?: WidgetContext | null;
  widget_context_deferred?: boolean;
  daemon_id?: string;
  daemon_changed?: boolean;
  events: ActivityEvent[];
  next_sequence: number;
  ui_events?: Array<{ sequence?: number; event: { type: string; name?: string; value?: unknown } }>;
  next_ui_sequence?: number;
  deliveries: Array<{ outbox_message_id: string; attempt_count?: number; message: string; task_id?: string; project_id: string; created_at: string; conversation_sequence: number; conversation_id?: string; conversation_created_at?: string }>;
  questions: Question[];
  conversation_has_unseen_messages?: boolean;
  conversation_deletion_revision?: string;
  active_owner_readback_message_id?: unknown;
  active_owner_waiting_message_id?: unknown;
  status: { active_work: Record<string, string>; activity: { state?: string }; queue?: { ready?: number; processing?: number; retry_wait?: number } };
};
const SETTINGS_ICONS = { dreaming: MoonStar, general: Settings, appearance: Palette, tools: Wrench, integrations: Plug, notifications: Bell, automations: CalendarClock, model: Brain, "system-one": Gauge, "agent-config": FileText, skills: Sparkles, "household-profile": House, members: UsersRound, "member-preferences": SlidersHorizontal };
const localDay = (timezone: string) => {
  const parts = new Intl.DateTimeFormat("en-CA", { timeZone: timezone || "UTC", year: "numeric", month: "2-digit", day: "2-digit" }).formatToParts(new Date());
  const values = Object.fromEntries(parts.map((part) => [part.type, part.value]));
  return `${values.year}-${values.month}-${values.day}`;
};
const messageLocalDay = (value: string | undefined, timezone: string) => {
  if (!value) return "";
  const parts = new Intl.DateTimeFormat("en-CA", { timeZone: timezone || "UTC", year: "numeric", month: "2-digit", day: "2-digit" }).formatToParts(new Date(value));
  const values = Object.fromEntries(parts.map((part) => [part.type, part.value]));
  return `${values.year}-${values.month}-${values.day}`;
};
const shiftDay = (value: string, amount: number) => { const date = new Date(`${value}T12:00:00Z`); date.setUTCDate(date.getUTCDate() + amount); return date.toISOString().slice(0, 10); };
const killSwitchMessages = new Map([
  ["cancel_requested", "Kill switch engaged. The conversation task is being cancelled."],
  ["cancel_unconfirmed", "Cancellation was requested, but recovery protection could not be confirmed."],
  ["effect_already_committed", "The task already took its action. Cancellation was too late."],
  ["denied", "Only an administrator can use the kill switch."],
  ["no_active_task", "Kill switch checked: no conversation task is running."],
]);

// Never advance past a reply committed between this read and the cursor write.
function markVisibleHistory(user: string, day: string, history: HistoryResponse) {
  const through = history.messages.reduce((highest, item) => Math.max(highest, item.sequence || 0), 0);
  return daemonRequest("desktop_mark_conversation_seen", { user, local_date: day, through_sequence: through });
}

export default function App({ diagnosticMode = "normal", diagnosticProjectId = "" }: { diagnosticMode?: DesktopDiagnosticMode; diagnosticProjectId?: string }) {
  const diagnosticBehavior = useMemo(() => desktopDiagnosticBehavior(diagnosticMode), [diagnosticMode]);
  const clientId = useRef(crypto.randomUUID()).current;
  const daemonId = useRef("");
  const delivered = useRef(new Set<string>());
  const conversationHistoryRequestRef = useRef(0);
  const conversationDeletionRevision = useRef("");
  const conversationHistoryLoadingRef = useRef(0);
  const messagesDuringHistoryRefresh = useRef<ChatMessage[] | null>(null);
  const messagesDuringConversationReloadRef = useRef(new Map<number, ChatMessage[]>());
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const surfacesRef = useRef<Record<string, A2uiSurface>>({});
  const dismissedScheduledSurfacesRef = useRef(readDismissedScheduledSurfaces(window.localStorage));
  const windowFocusedRef = useRef(document.hasFocus());
  const desktopNotifierRef = useRef(createDesktopNotifier({
    isFocused: () => windowFocusedRef.current,
    isNativeRuntime: () => "__TAURI_INTERNALS__" in window,
    playSound: playAlertSound,
  }));
  const [workLogHistoryRevision, setWorkLogHistoryRevision] = useState(0);
  const [messages, setMessages] = useState<ChatMessage[]>([{ id: "welcome", role: "assistant", content: "Alphonse Desktop is connected locally." }]);
  const [prompt, setPrompt] = useState("");
  const [toolActionLimit, setToolActionLimit] = useState("");
  const [composerProject, setComposerProject] = useState<{ id: string; name: string } | null>(null);
  const [connected, setConnected] = useState(false);
  const connectedRef = useRef(false);
  const [activity, setActivity] = useState("idle");
  const [mascotContext, setMascotContext] = useState(BASE_CONTEXT);
  const [questions, setQuestions] = useState<Question[]>([]);
  const problemStatesRef = useRef<{ user: string; statuses: Record<string, string> } | null>(null);
  const [contextProjects, setContextProjects] = useState<Project[]>([]);
  const [conversationDay, setConversationDay] = useState(() => localDay("UTC"));
  const conversationDayRef = useRef(conversationDay);
  const [latestCalendarApproval, setLatestCalendarApproval] = useState<(CalendarApproval & { owner: string })>();
  const calendarApprovalFocused = useCallback((id: string) =>
    setLatestCalendarApproval(latest => latest?.receipt.id === id ? { ...latest, focus: false } : latest), []);
  const [settingsTab, setSettingsTab] = useState<SettingsTab>("appearance");
  const [outlookSettingsRequested, setOutlookSettingsRequested] = useState(false);
  const [gmailSettingsOwner, setGmailSettingsOwner] = useState("");
  const gmailReturnMessageId = useRef("");
  const [gmailDiagnosticTarget, setGmailDiagnosticTarget] = useState<DiagnosticSettingsTarget>();
  const [awaitingDiagnosticAction, setAwaitingDiagnosticAction] = useState("");
  const [diagnosticHistoryRevision, setDiagnosticHistoryRevision] = useState(0);
  const refreshDiagnosticHistory = useCallback(() => {
    setConversationHasUnseenMessages(true);
    setDiagnosticHistoryRevision(revision => revision + 1);
  }, []);
  const onGmailOpened = useCallback(() => setGmailSettingsOwner(""), []);
  const [mcpSetupRequest, setMcpSetupRequest] = useState<(McpSetupRequest & { owner: string }) | undefined>();
  const [integrationsOverviewRevision, setIntegrationsOverviewRevision] = useState(0);
  const onOutlookOpened = useCallback(() => setOutlookSettingsRequested(false), []);
  const [workspace, setWorkspace] = useState<Workspace>("conversation");
  // Mount once per visit history so navigation preserves local forms and scroll.
  const [visited, setVisited] = useState<Set<Workspace>>(() => new Set(["conversation"]));
  const [returnWorkspace, setReturnWorkspace] = useState<Workspace>("conversation");
  const [workDestination, setWorkDestination] = useState<{ actor: string; view: DashboardDestination; revision: number }>();
  const [memberName, setMemberName] = useState("");
  const [isAdmin, setIsAdmin] = useState(false);
  const workspaceHostRef = useRef<HTMLDivElement>(null);
  const drawerToggleRef = useRef<HTMLButtonElement>(null);
  type NavigationFocus = "composer" | "outlook-settings" | "mcp-setup-review" | "gmail-recovery" | "gmail-settings" | "telegram-settings";
  const navigationFocus = useRef<NavigationFocus | undefined>(undefined);
  const mcpReturnMessageId = useRef("");
  const navigate = (next: Workspace, focus?: NavigationFocus) => {
    if (workspaceRequired && next !== "settings") return;
    navigationFocus.current = focus;
    if (next === "settings" && focus !== "gmail-settings") gmailReturnMessageId.current = "";
    if (focus !== "gmail-settings") {
      setGmailDiagnosticTarget(undefined);
      setAwaitingDiagnosticAction("");
    }
    if (next === "settings" && workspace !== "settings") setReturnWorkspace(workspace);
    if (next === "conversation" && workspace === "settings" && messages.some(message => message.integration_diagnostic)) {
      refreshDiagnosticHistory();
    }
    setVisited((current) => new Set([...current, next]));
    setWorkspace(next);
  };
  const closeSettings = () => {
    setGmailSettingsOwner("");
    navigate(returnWorkspace, gmailReturnMessageId.current ? "gmail-recovery" : undefined);
  };
  const returnFromDiagnosticSettings = () => {
    refreshDiagnosticHistory();
    navigate("conversation", "gmail-recovery");
  };
  const checkDiagnosticMaintenance = (actionId: string) => {
    setAwaitingDiagnosticAction(actionId);
    refreshDiagnosticHistory();
  };
  const openDiagnosticSettings = (target: DiagnosticSettingsTarget, messageId: string) => {
    gmailReturnMessageId.current = messageId;
    setGmailDiagnosticTarget({ ...target, timezone });
    setAwaitingDiagnosticAction("");
    setGmailSettingsOwner(target.owner);
    setOutlookSettingsRequested(false);
    setMcpSetupRequest(undefined);
    setIntegrationsOverviewRevision(revision => revision + 1);
    setSettingsTab("integrations");
    navigate("settings", "gmail-settings");
  };
  const openWork = (view?: DashboardDestination) => {
    if (view) setWorkDestination(previous => ({ actor: user, view, revision: (previous?.revision || 0) + 1 }));
    navigate("work");
  };
  useEffect(() => {
    const panel = workspaceHostRef.current?.querySelector<HTMLElement>(".workspace-panel:not([hidden])");
    const focus = navigationFocus.current;
    navigationFocus.current = undefined;
    const target = focus === "composer" && workspace === "conversation"
      ? textareaRef.current
      : focus === "outlook-settings" && workspace === "settings"
        ? panel?.querySelector<HTMLElement>("[data-outlook-settings-heading]")
        : focus === "mcp-setup-review" && workspace === "conversation"
          ? document.getElementById(`mcp-setup-review-${mcpReturnMessageId.current}`)
          : null;
    const gmailReturn = focus === "gmail-recovery" && workspace === "conversation"
      ? document.getElementById("integration-diagnostic-" + gmailReturnMessageId.current)
        ?? document.getElementById("partial-report-recovery-" + gmailReturnMessageId.current) : undefined;
    if (gmailReturn?.classList.contains("integration-diagnostic-card")) gmailReturn.scrollIntoView?.({ block: "nearest" });
    if (focus === "gmail-recovery") gmailReturnMessageId.current = "";
    (gmailReturn ?? target ?? panel)?.focus({ preventScroll: true });
    if (focus === "telegram-settings" && workspace === "settings" && panel) {
      // Settings mounts a newly visited section after it selects the tab.
      const frame = requestAnimationFrame(() => {
        const manage = panel.querySelector<HTMLButtonElement>("[data-manage-channel=telegram]");
        manage?.focus({ preventScroll: true });
        manage?.scrollIntoView?.({ block: "center" });
      });
      return () => cancelAnimationFrame(frame);
    }
  }, [workspace, settingsTab]);
  const [modal, setModal] = useState<Modal>(null);
  const [user, setUser] = useState("");
  const [householdEditor, setHouseholdEditor] = useState("");
  const canEditHousehold = isAdmin && Boolean(user) && householdEditor === user;
  const refreshHouseholdEditor = useCallback(async () => {
    try {
      const result = await daemonRequest<{ user: { user_id: string; role?: string; is_active?: boolean } | null }>("current_user");
      setHouseholdEditor(result.user?.is_active !== false && (result.user?.role === "admin" || result.user?.role === "owner")
        ? result.user.user_id : "");
    } catch {
      setHouseholdEditor("");
    }
  }, []);
  useEffect(() => {
    if (workspace === "settings" && user) void refreshHouseholdEditor();
  }, [workspace, user, refreshHouseholdEditor]);
  const { activate: activateDiagnostic, cancel: cancelDiagnostic, activationState: diagnosticActivation } = useIntegrationRecovery({
    owner: connected && isAdmin ? user : "", refreshHistory: refreshDiagnosticHistory, openSettings: openDiagnosticSettings,
  });
  const checkingDiagnostic = connected && isAdmin && messages.some(message => message.private_reply_owner === user
    && (message.integration_diagnostic?.recheck_status === "checking"
      || diagnosticActivation(message.integration_diagnostic?.action)?.pending && message.integration_diagnostic?.action?.kind === "recheck"));
  const waitingForMaintenance = Boolean(connected && isAdmin && workspace === "settings" && awaitingDiagnosticAction
    && gmailDiagnosticTarget?.actionId === awaitingDiagnosticAction && gmailDiagnosticTarget.owner === user);
  const confirmedMaintenance = waitingForMaintenance && messages.some(message => message.private_reply_owner === user
    && message.id === gmailDiagnosticTarget?.messageId
    && message.integration_diagnostic?.maintenance?.kind === gmailDiagnosticTarget?.kind);
  useEffect(() => {
    if (confirmedMaintenance) returnFromDiagnosticSettings();
  }, [confirmedMaintenance]);
  useEffect(() => {
    if (!waitingForMaintenance || !gmailDiagnosticTarget) return;
    const target = gmailDiagnosticTarget.diagnostic;
    const remaining = Date.parse(target.action?.expires_at ?? target.expires_at) - Date.now();
    if (remaining <= 0) {
      setAwaitingDiagnosticAction("");
      return;
    }
    const expiry = window.setTimeout(() => {
      refreshDiagnosticHistory();
      setAwaitingDiagnosticAction("");
    }, remaining);
    return () => window.clearTimeout(expiry);
  }, [waitingForMaintenance, gmailDiagnosticTarget, refreshDiagnosticHistory]);
  useEffect(() => {
    if (!checkingDiagnostic && !waitingForMaintenance) return;
    const timer = window.setInterval(refreshDiagnosticHistory, 1500);
    return () => window.clearInterval(timer);
  }, [checkingDiagnostic, waitingForMaintenance, refreshDiagnosticHistory]);
  const hasPrivateDiagnostic = connected && isAdmin && messages.some(message =>
    message.private_reply_owner === user && message.integration_diagnostic);
  const hasImages = connected && isAdmin && messages.some(message => message.imageHistory?.owner === user);
  const hasVisibleDiagnostic = (hasPrivateDiagnostic || hasImages) && workspace === "conversation";
  useEffect(() => {
    if (!hasVisibleDiagnostic || checkingDiagnostic) return;
    const timer = window.setInterval(refreshDiagnosticHistory, 15000);
    window.addEventListener("focus", refreshDiagnosticHistory);
    return () => {
      window.clearInterval(timer);
      window.removeEventListener("focus", refreshDiagnosticHistory);
    };
  }, [hasVisibleDiagnostic, checkingDiagnostic, refreshDiagnosticHistory]);
  const [ownerWorkerReady, setOwnerWorkerReady] = useState(false);
  const [ownerOnly, setOwnerOnly] = useState(false);
  const [ownerContinuationAvailable, setOwnerContinuationAvailable] = useState(false);
  const [ownerBlockingReason, setOwnerBlockingReason] = useState<string | null>(null);
  const [ownerBusySnapshot, setOwnerBusySnapshot] = useState<{ conversation: OwnerConversation | null; busy: boolean }>({ conversation: null, busy: false });
  const [ownerRecoverySnapshot, setOwnerRecoverySnapshot] = useState<{user: string; items: OwnerRecoveryItem[]}>({user: "", items: []});
  const ownerRecoveryItems = ownerRecoverySnapshot.user === user ? ownerRecoverySnapshot.items : [];
  const [ownerRecoveryCheck, setOwnerRecoveryCheck] = useState<{user: string; state: "loading" | "ready" | "failed"}>({user: "", state: "loading"});
  const [ownerReadback, setOwnerReadback] = useState<{ user: string; messageId: string }>();
  const activeOwnerReadbackMessageId = isAdmin && connected && ownerReadback?.user === user ? ownerReadback.messageId : undefined;
  const [reminderWidgetTarget, setReminderWidgetTarget] = useState<HTMLDivElement | null>(null);
  const [pendingTarget, setPendingTarget] = useState<HTMLDivElement | null>(null);
  const [reminderRecoveryTarget, setReminderRecoveryTarget] = useState<HTMLDivElement | null>(null);
  const reminderDaemon = daemonId.current;
  const commitments = useCommitments(connected && user && isAdmin && ownerOnly ? JSON.stringify([user, reminderDaemon]) : "");
  const refreshCommitments = commitments.refresh;
  const [ownerRecoveryNotice, setOwnerRecoveryNotice] = useState<{ conversation: OwnerConversation | null; messageId: string; text: string }>();
  const sessionEnabled = isAdmin && diagnosticMode === "normal";
  const session = useDesktopSession(user, sessionEnabled);
  const views = useConversationViews(user, conversationDay, connected && isAdmin && diagnosticBehavior.commitsPollResponses);
  const viewsRef = useRef(views);
  viewsRef.current = views;
  const historyLegacy = !isAdmin || views.history.legacy;
  const activityLegacy = !isAdmin || views.activity.legacy;
  // Only an explicit unsupported result enables compatibility polling.
  // Activity and history used fields of desktop_poll. Questions and saved
  // work have their own list commands and can fall back independently.
  const legacyCycle = !sessionEnabled || session.legacy || (!!session.data && (activityLegacy || historyLegacy));
  const transport = useRef({ session, legacyCycle });
  transport.current = { session, legacyCycle };
  // A fallback reader has no surviving cards. Replay from the start of
  // the retained journal and isolate polls already in flight on retirement.
  const pollCursors = useMemo(() => ({ activity: 0, ui: 0, deletion: undefined as string | undefined }), [activityLegacy, user]);
  const currentCursors = useRef(pollCursors);
  currentCursors.current = pollCursors;
  const [ownerSteering, setOwnerSteering] = useState<{user: string; items: OwnerSteer[]}>({user: "", items: []});
  const [ownerFollowupSnapshot, setOwnerFollowupSnapshot] = useState<{ user: string; items: OwnerFollowup[] }>({ user: "", items: [] });
  const ownerFollowups = views.work.legacy
    ? (ownerFollowupSnapshot.user === user ? ownerFollowupSnapshot.items : []) : views.work.data?.followups ?? [];
  const steering = views.work.legacy
    ? (ownerSteering.user === user ? ownerSteering.items : []) : views.work.data?.steering ?? [];
  const [conversationSendMode, setConversationSendMode] = useState<ConversationSendMode>("queue");
  useEffect(() => { setConversationSendMode(readConversationSendMode(window.localStorage, user)); }, [user]);
  const changeConversationSendMode = (mode: ConversationSendMode) => {
    setConversationSendMode(mode);
    writeConversationSendMode(window.localStorage, user, mode);
  };
  const [ownerAcknowledgementRetrying, setOwnerAcknowledgementRetrying] = useState(false);
  const [ownerClarificationNotice, setOwnerClarificationNotice] = useState("");
  const [legacyQuestions, setOwnerQuestions] = useState<OwnerQuestion[]>([]);
  const [legacyQuestionScope, setOwnerQuestionScope] = useState("");
  const ownerQuestions = views.questions.legacy ? legacyQuestions : views.questions.data ?? [];
  const ownerQuestionScope = views.questions.legacy ? legacyQuestionScope : views.questions.data ? user : "";
  const [ownerReplyTarget, setOwnerReplyTarget] = useState("");
  const liveWorkReply = useRef<DashboardQuestion | undefined>(undefined);
  const selectOwnerReply = useCallback((id: string) => {
    const selected = ownerQuestions.find(item => item.message_id === id);
    // Historical questions remain usable as context. Bind live decisions
    // to the exact version selected, even when the replacement looks identical.
    liveWorkReply.current = selected?.waiting_for_reply && selected.question_revision
      ? { id, kind: "owner", message: selected.question, revision: selected.question_revision }
      : undefined;
    setOwnerReplyTarget(id);
    setOwnerClarificationNotice("");
    if (id) setFailedReference(null);
  }, [ownerQuestions]);
  const [selectedQuestionContext, setSelectedQuestionContext] = useState<{ owner: string; id: string; title?: string }>();
  const [failedReferenceError, setFailedReferenceError] = useState("");
  const failedReferenceRemoveRef = useRef<HTMLButtonElement>(null);
  const [failedReference, setFailedReference] = useState<{ owner: string; id: string; quote: string; createdAt?: string } | null>(null);
  const [ownerRecoveryStopping, setOwnerRecoveryStopping] = useState("");
  const ownerRecoveryGeneration = useRef(0);
  const ownerQuestionGeneration = useRef(0);
  const ownerConversation = useMemo(() =>
    isAdmin ? new OwnerConversation(daemonRequest) : null,
    [isAdmin, user]);
  const [ownerLiveDeferrals, setOwnerLiveDeferrals] = useState<{
    conversation: OwnerConversation | null; items: Record<string, OwnerDeferral>;
  }>({ conversation: null, items: {} });
  const ownerConversationRef = useRef(ownerConversation);
  ownerConversationRef.current = ownerConversation;
  const composerDrafts = useOwnerComposerDrafts(ownerConversation, setPrompt, views.work);
  const {refreshDrafts} = composerDrafts;
  const ownerConversationBusy = ownerBusyFor(ownerBusySnapshot, ownerConversation);
  const setOwnerConversationBusy = useCallback((busy: boolean) => {
    if (ownerConversationRef.current === ownerConversation) setOwnerBusySnapshot({ conversation: ownerConversation, busy });
  }, [ownerConversation]);
  const ownerConversationNotice = useRef("");
  const [ownerFailureSnapshot, setOwnerFailureSnapshot] = useState<{user: string; items: ConversationFailureRecord[]}>({ user: "", items: [] });
  const ownerFailures = ownerFailureSnapshot.user === user ? ownerFailureSnapshot.items : [];
  useEffect(() => { setOwnerFailureSnapshot({ user, items: readConversationFailures(window.localStorage, user) }); }, [user]);
  const updateOwnerFailures = (change: (items: ConversationFailureRecord[]) => ConversationFailureRecord[]) => {
    setOwnerFailureSnapshot((current) => {
      const items = change(current.user === user ? current.items : readConversationFailures(window.localStorage, user));
      saveConversationFailures(window.localStorage, user, items);
      return { user, items };
    });
  };
  const showOwnerRequestFailure = (cause: OwnerRequestFailed) => {
    updateOwnerFailures((current) => {
      const other = current.filter((item) => item.messageId !== cause.messageId);
      // A restored daemon may have an earlier checkpoint for the same ID.
      // Cancellation belongs to authorized history, never local notice storage.
      return cause.scheduleNotice || cause.failureCode === "cancelled" ? other : [...other, { messageId: cause.messageId,
        failureCode: cause.failureCode || "", dismissed: false, recovery: cause.recovery }];
    });
    if (cause.scheduleNotice) void refreshOwnerQuestions();
    if (cause.failureCode === "cancelled") setConversationHasUnseenMessages(true);
    if (cause.partialReport || cause.scheduleNotice) {
      setMessages((current) => current.map((message) => message.id === cause.messageId
        ? { ...message, failure_code: cause.failureCode, failure_recovery: cause.partialReport,
          schedule_failure: cause.scheduleNotice?.reason, schedule_reply_to: cause.scheduleNotice?.replyTo } : message));
      setConversationHasUnseenMessages(true);
    }
    ownerConversationNotice.current = "";
    setError("");
  };
  const retryOwnerAcknowledgement = async () => {
    if (!ownerConversation || ownerAcknowledgementRetrying) return;
    const current = ownerConversation;
    setOwnerAcknowledgementRetrying(true);
    try {
      const confirmed = await current.retryAcknowledgement();
      if (ownerConversationRef.current !== current) return;
      setOwnerConversationBusy(current.hasPending());
      if (confirmed) {
        ownerConversationNotice.current = "";
        setError("");
        setConversationHasUnseenMessages(true);
        void refreshOwnerRecovery();
        void refreshOwnerQuestions();
      }
    } catch (cause) {
      if (ownerConversationRef.current !== current) return;
      setOwnerConversationBusy(current.hasPending());
      if (cause instanceof OwnerRequestFailed) {
        showOwnerRequestFailure(cause);
      } else {
        const message = cause instanceof Error ? cause.message : "Saving the answer could not be confirmed.";
        ownerConversationNotice.current = message;
        setError(message);
      }
    } finally {
      setOwnerAcknowledgementRetrying(false);
    }
  };

  useEffect(() => {
    if (!isAdmin) { setOwnerWorkerReady(false); setOwnerOnly(false); setOwnerContinuationAvailable(false); setOwnerBlockingReason(null); return; }
    let active = true;
    const check = () => void daemonRequest<OwnerCapability>("experimental_owner_status", {})
      .then((status) => { if (active) {
        setOwnerWorkerReady(status.processing_ready === true);
        setOwnerContinuationAvailable(status.continuation_available === true);
        // Older owner daemons did not send owner_only, but a ready owner
        // worker still implies their generic queue cannot process messages.
        setOwnerOnly(status.owner_only === true || status.processing_ready === true);
        setOwnerBlockingReason(typeof status.blocking_reason === "string" ? status.blocking_reason : null);
      } })
      .catch(() => { if (active) { setOwnerWorkerReady(false); setOwnerOnly(false); setOwnerContinuationAvailable(false); setOwnerBlockingReason(null); } });
    check();
    const interval = window.setInterval(check, 10000);
    return () => { active = false; window.clearInterval(interval); };
  }, [isAdmin]);
  const refreshOwnerRecovery = useCallback(async () => {
    if (!connectedRef.current || !user) return;
    const generation = ++ownerRecoveryGeneration.current;
    try {
      const items = await listOwnerRecovery(daemonRequest);
      if (generation === ownerRecoveryGeneration.current) {
        setOwnerRecoverySnapshot({user, items});
        setOwnerRecoveryCheck({user, state: "ready"});
      }
    } catch {
      if (generation === ownerRecoveryGeneration.current) setOwnerRecoveryCheck({user, state: "failed"});
    }
  }, [user]);
  const previousOwnerReadback = useRef<string | undefined>(undefined);
  useEffect(() => {
    const previous = previousOwnerReadback.current;
    previousOwnerReadback.current = activeOwnerReadbackMessageId;
    if (previous && previous !== activeOwnerReadbackMessageId && isAdmin && connected) {
      void refreshOwnerRecovery();
    }
  }, [activeOwnerReadbackMessageId, connected, isAdmin, refreshOwnerRecovery]);
  const refreshOwnerQuestions = useCallback(async () => {
    if (!viewsRef.current.questions.legacy) {
      await viewsRef.current.questions.refresh();
      return;
    }
    const generation = ++ownerQuestionGeneration.current;
    try {
      const items = await listOwnerQuestions(daemonRequest);
      if (generation === ownerQuestionGeneration.current) { setOwnerQuestions(items); setOwnerQuestionScope(user); }
    } catch {
      if (generation === ownerQuestionGeneration.current) { setOwnerQuestions([]); setOwnerQuestionScope(""); }
    }
  }, [user]);
  useEffect(() => {
    // Do not carry a prior account's selected or visible question across a
    // user/mode change while the newly scoped list is loading.
    setOwnerQuestions([]);
    setOwnerQuestionScope("");
    liveWorkReply.current = undefined;
    setOwnerReplyTarget("");
    setFailedReference(null);
    setFailedReferenceError("");
    if (!isAdmin) {
      ++ownerRecoveryGeneration.current;
      ++ownerQuestionGeneration.current;
      setOwnerRecoverySnapshot({user, items: []});
      return;
    }
    void refreshOwnerRecovery();
    const interval = window.setInterval(() => { void refreshOwnerRecovery(); void refreshCommitments(); }, 10000);
    return () => { ++ownerRecoveryGeneration.current; ++ownerQuestionGeneration.current; window.clearInterval(interval); };
  }, [isAdmin, refreshOwnerRecovery, refreshOwnerQuestions, refreshCommitments, user]);
  useEffect(() => {
    if (!isAdmin || !views.questions.legacy) return;
    void refreshOwnerQuestions();
    const timer = window.setInterval(() => void refreshOwnerQuestions(), 10000);
    return () => {
      ++ownerQuestionGeneration.current;
      setOwnerQuestionScope("");
      window.clearInterval(timer);
    };
  }, [views.questions.legacy, refreshOwnerQuestions, isAdmin]);
  useEffect(() => {
    if (!views.work.legacy) {
      setOwnerFollowupSnapshot({ user, items: [] });
      setOwnerSteering({ user, items: [] });
    }
  }, [user, views.work.legacy]);
  const stopOwnerRequest = useCallback(async (messageId: string) => {
    if (ownerRecoveryStopping) return;
    const setNotice = (text: string) => {
      if (ownerConversationRef.current === ownerConversation) {
        setOwnerRecoveryNotice({ conversation: ownerConversation, messageId, text });
      }
    };
    setOwnerRecoveryStopping(messageId);
    try {
      if (ownerRecoveryItems.some((item) => item.message_id === messageId && item.can_cancel_active)) {
        await stopOwnerReadback(daemonRequest, messageId);
        setOwnerReadback((current) => current?.user === user && current.messageId === messageId ? undefined : current);
        setNotice(ownerReadbackCopy().stopping);
        await refreshOwnerRecovery();
        return;
      }
      const delivery = await abandonOwnerRequest(daemonRequest, messageId);
      if (ownerConversationRef.current !== ownerConversation) return;
      ownerConversation?.forgetAbandoned(messageId);
      setOwnerLiveDeferrals((current) => {
        if (current.conversation !== ownerConversation || !current.items[messageId]) return current;
        const items = { ...current.items };
        delete items[messageId];
        return { ...current, items };
      });
      setOwnerRecoverySnapshot((current) => current.user === user
        ? { ...current, items: current.items.filter((item) => item.message_id !== messageId) } : current);
      setOwnerConversationBusy(ownerConversation?.hasPending() || false);
      const notice = delivery === "unconfirmed"
        ? "Request stopped. Whether its answer was shown is still unconfirmed; it was not retried."
        : "Request stopped. No answer pickup was recorded; it was not retried.";
      setNotice(notice + (ownerConversation?.hasUncertainSubmission()
        ? " Reopen Desktop to clear the unconfirmed submission from this session." : ""));
      await refreshOwnerRecovery();
    } catch {
      setNotice("This request could not be stopped. It may still be running; check again later.");
    } finally {
      setOwnerRecoveryStopping((current) => current === messageId ? "" : current);
    }
  }, [ownerRecoveryStopping, ownerRecoveryItems, user, ownerConversation, setOwnerConversationBusy, refreshOwnerRecovery]);
  useEffect(() => { setComposerProject(null); setToolActionLimit(""); }, [user]);
  const { state: drawer, act: changeDrawer, saveFailed: drawerSaveFailed, reconcile: reconcileWidgets } = useAtHand(user);
  const [widgetContext, setWidgetContext] = useState<WidgetContext>();
  const [widgetItem, setWidgetItem] = useState<{ member: string; artifactId: string; itemId: string; family: CoordinationData["family"] }>();

  const drawerIdsRef = useRef<string[]>([]);
  drawerIdsRef.current = drawer.widgets.filter((widget) => widget.kind === "skill").map((widget) => widget.id);
  const atHandOpen = Boolean(user && drawer.open);
  const [questionsMember, setQuestionsMember] = useState("");
  const questionFocusRef = useRef("");
  const [workspaceRequired, setWorkspaceRequired] = useState(false);
  const [error, setError] = useState("");
  const ownerConversationWorking = ownerConversationBusy && connected && !error && Boolean(ownerConversation?.isWorking());
  const [activityStartedAt, setActivityStartedAt] = useState<number>();
  useEffect(() => {
    setActivityStartedAt(ownerConversationWorking ? Date.now() : undefined);
  }, [ownerConversationWorking]);
  const [surfaces, setSurfaces] = useState<Record<string, import("./a2ui").A2uiSurface>>({});
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [navigationQuery, setNavigationQuery] = useState("");
  const commandMenuRef = useRef<HTMLDetailsElement>(null);
  const [activityMember, setActivityMember] = useState("");
  const historyMemberRef = useRef("");
  const [queueHistory, setQueueHistory] = useState<QueueSample[]>([]);
  const [conversationHasUnseenMessages, setConversationHasUnseenMessages] = useState(false);
  const [timezone, setTimezone] = useState("UTC");
  const timezoneRef = useRef(timezone);
  const archivedProgressRef = useRef<Record<string, A2uiSurface>>({});
  const [archivedProgress, setArchivedProgress] = useState<Record<string, A2uiSurface>>({});
  const [progressTaskIds, setProgressTaskIds] = useState<string[]>([]);
  const { timelineRef, rememberPosition } = useConversationScroll({
    scope: JSON.stringify([user, conversationDay, timezone]),
    visible: workspace === "conversation",
    messages,
    working: ownerConversationWorking,
    progressIds: progressTaskIds,
  });
  const [enterToSend, setEnterToSend] = useState(() => window.localStorage.getItem("alphonse.desktop.enterToSend") !== "false");
  const [desktopStyle, setDesktopStyle] = useState<DesktopStyle>("system");
  const [widgetCatalogOpen, setWidgetCatalogOpen] = useState(false);
  const [mascotMotion, setMascotMotion] = useState(() => window.localStorage.getItem("alphonse.desktop.mascotMotion") !== "false");
  useEffect(() => { window.localStorage.setItem("alphonse.desktop.mascotMotion", String(mascotMotion)); }, [mascotMotion]);
  const [desktopNotifications, setDesktopNotifications] = useState<DesktopNotificationPreferences>(() => readDesktopNotificationPreferences(window.localStorage));
  const [diagnosticRenderTick, forceDiagnosticRender] = useState(0);
  const [ownerWorking, setOwnerWorking] = useState(false);
  const currentAvatarState = avatarState(connected, error, ownerOnly ? (ownerWorking ? activity : "idle") : activity, ownerConversationBusy);
  const currentAvatarStateLabel = views.activity.failed && currentAvatarState === "idle" ? "Activity unavailable"
    : currentAvatarState === "doing" && ownerWorking ? "Working" : avatarStateLabel(currentAvatarState);
  conversationDayRef.current = conversationDay;
  timezoneRef.current = timezone;

  const dismissScheduledSurface = useCallback((surfaceId: string) => {
    dismissedScheduledSurfacesRef.current = rememberDismissedScheduledSurface(
      window.localStorage,
      dismissedScheduledSurfacesRef.current,
      surfaceId,
    );
    surfacesRef.current = withoutSurface(surfacesRef.current, surfaceId);
    setSurfaces((current) => withoutSurface(current, surfaceId));
  }, []);

  const appendMessage = useCallback((message: ChatMessage) => {
    const messageDay = messageLocalDay(message.created_at, timezoneRef.current);
    if (messageDay && messageDay !== conversationDayRef.current) return;
    messagesDuringHistoryRefresh.current?.push(message);
    const loadingRequest = conversationHistoryLoadingRef.current;
    if (loadingRequest) {
      const pending = messagesDuringConversationReloadRef.current.get(loadingRequest) || [];
      messagesDuringConversationReloadRef.current.set(loadingRequest, [...pending, message]);
    }
    setMessages((current) => {
      // Polls repeat pending questions. Preserve identity (and reading position)
      // when that message is already present instead of triggering auto-scroll.
      if (!message.private_reply_owner && current.some((existing) => existing.id === message.id)) return current;
      const next = mergeFreshConversationHistory(current, [message]);
      return next;
    });
  }, []);

  // A pending result can lose its source between delivery attempts.
  const replaceScheduledMessage = useCallback((replacement: ChatMessage) => {
    setMessages(current => current.map(item => item.id === replacement.id && item.source === "scheduled"
      ? { ...item, content: replacement.content } : item));
  }, []);

  const pollScope = useMemo(() => ({user, isAdmin, conversationDay, diagnosticMode}), [user, isAdmin, conversationDay, diagnosticMode]);
  const pollScopeRef = useRef(pollScope);
  pollScopeRef.current = pollScope;
  const pollRunner = useRef(new DesktopPollCycle());
  const widgetReads = useRef(new DesktopPollCycle());
  const widgetSession = useRef(0);
  useLayoutEffect(() => {
    conversationDeletionRevision.current = "";
    daemonId.current = "";
    ++widgetSession.current;
    setWidgetContext(undefined);
  }, [user]);
  const refreshWidgets = useCallback((expectedDaemon: string, catchUp = false) => {
    if (!expectedDaemon) return;
    const epoch = widgetSession.current;
    const isCurrent = () => pollScopeRef.current === pollScope && widgetSession.current === epoch
      && daemonId.current === expectedDaemon && connectedRef.current;
    void widgetReads.current.run(async () => {
      if (!isCurrent()) return;
      try {
        const reply = await daemonRequest<{daemon_id: string; widget_context: WidgetContext | null}>("desktop_widget_context", {
          user, widget_ids: drawerIdsRef.current,
        });
        if (!isCurrent() || reply?.daemon_id !== expectedDaemon
            || (reply.widget_context && reply.widget_context.member !== user)) return;
        const context = reply.widget_context ?? undefined;
        setWidgetContext(context);
        reconcileWidgets(context);
      } catch {
        if (isCurrent()) setWidgetContext(undefined);
      }
    }, catchUp);
  }, [pollScope, reconcileWidgets, user]);

  const invalidateConversationHistory = useCallback(() => {
    ++conversationHistoryRequestRef.current;
    conversationHistoryLoadingRef.current = 0;
    messagesDuringConversationReloadRef.current.clear();
    messagesDuringHistoryRefresh.current = null;
    setWorkLogHistoryRevision((revision) => revision + 1);
    setMessages((current) => current.map((message) => {
      const partial = decodePartialReport(message.failure_recovery);
      if (!partial && !message.action_recovery && !message.integration_diagnostic && !message.imageHistory) return message;
      return { ...message, action_recovery: undefined, integration_diagnostic: undefined, imageHistory: undefined,
        failure_recovery: partial ? undefined : message.failure_recovery };
    }));
  }, []);

  useEffect(() => {
    if (!hasPrivateDiagnostic && !hasImages && !waitingForMaintenance) return;
    const authorityChanged = () => {
      invalidateConversationHistory();
      refreshDiagnosticHistory();
    };
    window.addEventListener(INTEGRATION_AUTHORITY_CHANGED, authorityChanged);
    return () => window.removeEventListener(INTEGRATION_AUTHORITY_CHANGED, authorityChanged);
  }, [hasPrivateDiagnostic, hasImages, waitingForMaintenance, invalidateConversationHistory, refreshDiagnosticHistory]);

  const applyActivity = useCallback((response: ActivitySnapshot, daemonChanged: boolean, pendingQuestions: Question[], snapshot = false) => {
    const polledAt = Date.now();
    const historyMemberChanged = historyMemberRef.current !== user;
    historyMemberRef.current = user;
    setActivityMember(user);
    setQueueHistory((current) => appendQueueSample(daemonChanged || historyMemberChanged ? [] : current, {
      ready: response.status.queue?.ready || 0,
      processing: response.status.queue?.processing || 0,
    }, polledAt));
    const cards = snapshot ? response.cards : undefined;
    const newProgressTaskIds = cards?.ids ?? taskProgressIds(response.ui_events || []);
    if (snapshot) setProgressTaskIds(newProgressTaskIds);
    else if (newProgressTaskIds.length) {
      setProgressTaskIds((current) => [...current, ...newProgressTaskIds.filter((taskId) => !current.includes(taskId))]);
    }
    const progressProjection = cards ?? projectTaskProgress(
      snapshot ? {} : surfacesRef.current,
      snapshot ? {} : archivedProgressRef.current,
      response.ui_events || [],
      activityStopped(response),
    );
    const previousProblems = problemStatesRef.current?.user === user ? problemStatesRef.current.statuses : null;
    const currentProblems: Record<string, string> = {};
    for (const [rawId, surface] of Object.entries({ ...progressProjection.surfaces, ...progressProjection.archived })) {
      const taskId = rawId.replace(/^task-progress:/, "");
      const status = String(surface.dataModel.status || "").toLowerCase();
      currentProblems[taskId] = status;
      if (!desktopNotifications.workProblems || !previousProblems || previousProblems[taskId] === status || (status !== "failed" && status !== "blocked")) continue;
      const updated = String(surface.dataModel.updated_at || "");
      void desktopNotifierRef.current.notify({ id: `problem:${taskId}:${status}:${updated}`, title: status === "failed" ? "Work failed" : "Work needs attention", body: String(surface.dataModel.title || surface.dataModel.goal || "Open Alphonse to review the work.") }, desktopNotifications);
    }
    problemStatesRef.current = { user, statuses: currentProblems };
    archivedProgressRef.current = progressProjection.archived;
    setArchivedProgress(progressProjection.archived);
    const projectedSurfaces = withoutDismissedSurfaces(
      reconcileQuestionSurfaces(progressProjection.surfaces, pendingQuestions),
      dismissedScheduledSurfacesRef.current,
    );
    surfacesRef.current = projectedSurfaces;
    setSurfaces(projectedSurfaces);
    setOwnerWorking(response.status.activity.state === "working" || !!response.status.queue?.processing);
    const latest = response.events.at(-1);
    setActivity(capdActivityLabel(latest, response.status.queue?.processing ? "working" : response.status.activity.state || "idle"));
  }, [user, desktopNotifications]);
  const clearActivity = useCallback(() => {
    surfacesRef.current = {};
    archivedProgressRef.current = {};
    setSurfaces({});
    setArchivedProgress({});
    setProgressTaskIds([]);
    setActivity("idle");
    setOwnerWorking(false);
    setQueueHistory([]);
  }, []);
  useLayoutEffect(() => {
    // An unsupported response can retire a live watch directly. A replay
    // may omit previously visible tasks, so it starts from an empty view.
    if (activityLegacy) clearActivity();
  }, [activityLegacy, clearActivity, user]);
  useLayoutEffect(() => {
    if (activityLegacy) return;
    const data = views.activity.data;
    if (!data || data.daemon_id !== daemonId.current) clearActivity();
    else applyActivity(data, false, [], true);
  }, [views.activity.data, activityLegacy, applyActivity, clearActivity, reminderDaemon]);

  type Connection = Pick<PollResponse, "daemon_id" | "daemon_changed" | "active_owner_readback_message_id" | "mascot">;
  function changedDaemon(response: Connection) {
    return Boolean(response.daemon_changed || (daemonId.current && response.daemon_id && daemonId.current !== response.daemon_id));
  }
  const acceptConnection = useCallback((response: Connection, replayActivity = false) => {
    const daemonChanged = changedDaemon(response);
    if (response.daemon_id) daemonId.current = response.daemon_id;
    const readbackId = response.active_owner_readback_message_id;
    setOwnerReadback((previous) => isAdmin && typeof readbackId === "string" && /^[0-9a-f]{32}$/.test(readbackId)
      ? (previous?.user === user && previous.messageId === readbackId ? previous : { user, messageId: readbackId })
      : undefined);
    if (daemonChanged) {
      invalidateConversationHistory();
      ++widgetSession.current;
      setWidgetContext(undefined);
    }
    if (daemonChanged || replayActivity) {
      archivedProgressRef.current = {};
      setArchivedProgress({});
      setProgressTaskIds([]);
      const retainedSurfaces = withoutTaskProgressSurfaces(surfacesRef.current);
      surfacesRef.current = retainedSurfaces;
      setSurfaces(retainedSurfaces);
    }
    const mustRefreshRecovery = !connectedRef.current || daemonChanged;
    if (mustRefreshRecovery) {
      setOwnerLiveDeferrals({ conversation: null, items: {} });
      ++ownerRecoveryGeneration.current;
      ++ownerQuestionGeneration.current;
      setOwnerRecoveryCheck({user, state: "loading"});
      setOwnerQuestionScope("");
    }
    connectedRef.current = true;
    setConnected(true);
    if (mustRefreshRecovery && isAdmin) {
      void refreshOwnerRecovery();
      if (viewsRef.current.questions.legacy) void refreshOwnerQuestions();
    }
    if (mustRefreshRecovery) setError(ownerConversationNotice.current);
    setQuestionsMember(user);
    setMascotContext(response.mascot || BASE_CONTEXT);
    return mustRefreshRecovery;
  }, [invalidateConversationHistory, isAdmin, refreshOwnerQuestions, refreshOwnerRecovery, user]);

  const loseConnection = useCallback((cause: unknown) => {
    if (connectedRef.current || conversationHistoryLoadingRef.current || messagesDuringHistoryRefresh.current) {
      invalidateConversationHistory();
    }
    connectedRef.current = false;
    ++widgetSession.current;
    setWidgetContext(undefined);
    ++ownerRecoveryGeneration.current;
    ++ownerQuestionGeneration.current;
    setOwnerRecoveryCheck({user, state: "loading"});
    setOwnerQuestionScope("");
    setOwnerReadback(undefined);
    setConnected(false);
    setMascotContext(BASE_CONTEXT);
    setError(cause instanceof Error ? cause.message : "Daemon connection lost");
    setActivity("idle");
  }, [invalidateConversationHistory, user]);

  useLayoutEffect(() => {
    if (!sessionEnabled || !user || session.legacy) return;
    if (session.data) {
      acceptConnection(session.data);
      setQuestions(current => current.length ? [] : current);
    } else {
      ++widgetSession.current;
      setWidgetContext(undefined);
      setOwnerReadback(undefined);
      setMascotContext(BASE_CONTEXT);
      if (session.failed) loseConnection(new Error(session.denied
        ? "Desktop session access is unavailable." : "Daemon connection lost"));
    }
  }, [sessionEnabled, user, session.legacy, session.data, session.failed, session.denied, acceptConnection, loseConnection]);

  // Widget bindings can include files and account permissions that do not
  // emit journal events. Revalidate while a bound widget is in use.
  const requestedWidgets = JSON.stringify(drawerIdsRef.current);
  const liveWidgets = (atHandOpen || !!widgetItem) && drawerIdsRef.current.length > 0;
  useEffect(() => {
    const current = session.data;
    if (legacyCycle || !current) return;
    ++widgetSession.current;
    refreshWidgets(current.daemon_id, true);
    const timer = liveWidgets ? window.setInterval(() => refreshWidgets(current.daemon_id), 3000) : undefined;
    return () => { ++widgetSession.current; window.clearInterval(timer); };
  }, [legacyCycle, session.data, requestedWidgets, atHandOpen, liveWidgets, refreshWidgets]);

  const checkOwner = useCallback(async (waiting: unknown, isCurrent: () => boolean) => {
    if (ownerConversation && isCurrent()) {
      try {
        // Legacy polling owns these reads only after explicit negotiation.
        if (viewsRef.current.work.legacy) {
          try {
            await refreshDrafts();
            if (!isCurrent()) return;
          } catch { /* Existing work can still be polled. */ }
          try {
            const steering = await daemonRequest<{items: OwnerSteer[]}>("experimental_owner_steer_list", {});
            if (!isCurrent()) return;
            if (ownerConversationRef.current === ownerConversation) setOwnerSteering({user, items: steering.items});
          } catch { /* Existing work can still be polled. */ }
        }
        const waitingId = waiting;
        if (isAdmin && typeof waitingId === "string" && ownerConversationRef.current === ownerConversation) {
          try {
            await ownerConversation.adoptWaiting(waitingId);
          } catch { /* Existing work can still be polled. */ }
        }
        if (!isCurrent()) return;
        // Follow-up discovery is independent of the original answer and its acknowledgement.
        try {
          const legacy = viewsRef.current.work.legacy;
          const followupResult = legacy
            ? await daemonRequest<{items: OwnerFollowup[]}>("experimental_owner_followup_list", {})
            : { items: viewsRef.current.work.data?.followups ?? [] };
          if (!isCurrent() || ownerConversationRef.current !== ownerConversation) return;
          if (legacy !== viewsRef.current.work.legacy) return;
          if (legacy) setOwnerFollowupSnapshot({ user, items: followupResult.items });
          const released = followupResult.items.find((item) => item.status === "released");
          if (released && !ownerConversation.hasPending()) await ownerConversation.adoptReleased(released.id);
        } catch {
          // Preserve the last list and continue pickup/acknowledgement of existing work.
        }
        if (!isCurrent()) return;
        // A receipt can finish independently of rendering. Never append a
        // delayed pickup to a retired audience or over a verified private
        // history entry (for example after access was withdrawn during ACK).
        const atPickup = viewsRef.current.history;
        const acknowledgementRecovered = await ownerConversation.poll((messageId, answer, kind, committedEffect, privateReply, privateSurface, outlookInbox, mcpDraft, actionRecovery, privateCardCompanion, replyLanguage) => {
          // Pickup belongs to the conversation owner. appendMessage checks
          // the currently displayed day if the view changed during pickup.
          const live = viewsRef.current.history;
          if (!isCurrent() || ownerConversationRef.current !== ownerConversation ||
              atPickup.legacy !== live.legacy || (!live.legacy &&
                (!live.data || !atPickup.generation || atPickup.generation !== live.generation))) return;
          if (actionRecovery) {
            setMessages((current) => current.map((message) => message.id === messageId && message.role === "user"
              ? { ...message, action_recovery: actionRecovery } : message));
          }
          appendMessage({
            // Match the daemon's durable outbound:owner:<message_id> source
            // identity so a later history refresh does not duplicate it.
            id: `owner:${messageId}`, role: "assistant", content: answer,
            created_at: new Date().toISOString(), project_id: "", committed_effect: committedEffect,
            private_reply_owner: privateReply ? user : undefined,
            private_reply_plain_text: privateReply === "gmail" || privateReply === "outlook" || privateReply === "mcp" || undefined,
            private_reply_surface: privateSurface,
            private_card_companion: privateCardCompanion, reply_language: replyLanguage,
            private_outlook_inbox: outlookInbox,
            private_mcp_setup_draft: mcpDraft,
          });
          setOwnerClarificationNotice(kind === "question"
            ? "After the question is confirmed, select it below to include it in a new reply request."
            : "");
        }, {
          canPickUp: () => {
            const live = viewsRef.current.history;
            return isCurrent() && ownerConversationRef.current === ownerConversation &&
              (atPickup.legacy ? live.legacy : !!live.data && live.generation === atPickup.generation);
          },
          onPrivateHistory: () => {
            // A delayed receipt can outlive a grant. Render only the
            // checked history, including when running with an older peer.
            if (!isCurrent() || ownerConversationRef.current !== ownerConversation) return;
            if (viewsRef.current.history.legacy) {
              invalidateConversationHistory();
              setConversationHasUnseenMessages(true);
            }
          },
          onDeferral: (messageId, work, changed) => {
            if (!isCurrent() || ownerConversationRef.current !== ownerConversation) return;
            setOwnerLiveDeferrals((current) => {
              const items = current.conversation === ownerConversation ? current.items : {};
              if (sameOwnerDeferral(items[messageId], work)) return current;
              const updated = { ...items };
              if (work) updated[messageId] = work;
              else delete updated[messageId];
              return { conversation: ownerConversation, items: updated };
            });
            if (!work) {
              setOwnerRecoverySnapshot((current) => current.user === user ? { ...current,
                items: current.items.filter((item) => item.message_id !== messageId || item.status !== "deferred") } : current);
            }
            if (changed) void refreshOwnerRecovery();
          },
          onAcknowledged: () => {
            if (!isCurrent() || !connectedRef.current || ownerConversationRef.current !== ownerConversation) return;
            // A reconnect can discover a ready answer just before this ACK.
            // Supersede that read so it cannot leave a stale Show answer action.
            void refreshOwnerRecovery();
            void refreshOwnerQuestions();
          },
        });
        if (!isCurrent() || ownerConversationRef.current !== ownerConversation) return;
        setOwnerConversationBusy(ownerConversation.hasPending());
        if (acknowledgementRecovered) {
          ownerConversationNotice.current = "";
          setError("");
          setConversationHasUnseenMessages(true);
        }
      } catch (cause) {
        if (!isCurrent() || ownerConversationRef.current !== ownerConversation) return;
        setOwnerConversationBusy(ownerConversation.hasPending());
        if (cause instanceof OwnerRequestFailed) {
          showOwnerRequestFailure(cause);
        } else {
          ownerConversationNotice.current = cause instanceof Error ? cause.message : "Owner conversation needs attention.";
          setError(ownerConversationNotice.current);
        }
      }
    }
  }, [appendMessage, invalidateConversationHistory, isAdmin, ownerConversation, refreshDrafts, refreshOwnerQuestions, refreshOwnerRecovery, setOwnerConversationBusy, user]);

  const pollOnce = useCallback(async () => {
    const { session: current, legacyCycle: compatibility } = transport.current;
    const isCurrent = () => pollScopeRef.current === pollScope && transport.current.legacyCycle === compatibility
      && transport.current.session.generation === current.generation;
    if (!isCurrent()) return;
    if (!compatibility) {
      if (current.data && connectedRef.current && viewsRef.current.history.data) await checkOwner(current.data.active_owner_waiting_message_id, isCurrent);
      return;
    }
    // Startup resolves the real owner asynchronously. Avoid polling with an
    // empty actor, which the daemon refuses for an onboarded household.
    try {
      const response = await pollForKnownUser(user, () => daemonRequest<PollResponse>("desktop_poll", {
        client_id: clientId,
        user,
        project_id: "",
        local_date: conversationDay,
        after_sequence: pollCursors.activity,
        after_ui_sequence: pollCursors.ui,
        daemon_id: daemonId.current,
        include_owner_readback: isAdmin,
        include_owner_waiting: isAdmin,
        client_capabilities: { supportedCatalogIds: [DESKTOP_CATALOG_ID], widgetIds: drawerIdsRef.current, deferredWidgetContext: true,
          watchedViews: [...(activityLegacy ? [] : ["activity"]), ...(historyLegacy ? [] : ["conversation"])] },
        limit: 50,
      }));
      if (!response || !isCurrent()) return;
      const daemonChanged = changedDaemon(response);
      const legacyActivity = activityLegacy && currentCursors.current === pollCursors;
      const replayActivity = legacyActivity && !daemonChanged && pollCursors.deletion !== undefined
        && response.conversation_deletion_revision !== pollCursors.deletion;
      if (legacyActivity) {
        pollCursors.deletion = response.conversation_deletion_revision;
        pollCursors.activity = replayActivity ? 0 : response.next_sequence;
        pollCursors.ui = replayActivity ? 0 : response.next_ui_sequence ?? pollCursors.ui;
      }
      if (!diagnosticBehavior.commitsPollResponses) return;
      const mustRefreshRecovery = acceptConnection(response, replayActivity);
      if (response.widget_context_deferred === true) {
        refreshWidgets(response.daemon_id ?? "");
      } else {
        const context = response.widget_context ?? undefined;
        setWidgetContext(context);
        reconcileWidgets(context);
      }
      setQuestions((current) => reuseQuestions(current, response.questions));
      response.questions.forEach((question) => appendMessage({
        id: `question:${question.question_id}`,
        role: "assistant",
        content: question.message,
        source: "desktop",
        created_at: question.created_at,
        project_id: question.project_id,
        sequence: question.conversation_sequence,
      }));
      response.questions.forEach((question) => {
        const projectName = contextProjects.find((item) => item.project_id === question.project_id)?.name || "";
        if (desktopNotifications.questions) void desktopNotifierRef.current.notify(notificationForQuestion(question, projectName), desktopNotifications);
      });
      if (historyLegacy && (!isAdmin || viewsRef.current.history.legacy)) {
        const revision = response.conversation_deletion_revision;
        const conversationDeleted = typeof revision === "string" && revision !== conversationDeletionRevision.current;
        if (conversationDeleted) conversationDeletionRevision.current = revision;
        setConversationHasUnseenMessages((current) => current || conversationDeleted
          || (mustRefreshRecovery && isAdmin) || Boolean(response.conversation_has_unseen_messages));
      }
      if (legacyActivity && !replayActivity) {
        applyActivity(response, daemonChanged, response.questions);
      }
      for (const delivery of response.deliveries) {
        if (!isCurrent()) return;
        if (delivered.current.has(delivery.outbox_message_id)) {
          // A previous acknowledgement may have expired before reaching the daemon.
          // Confirm this acquisition without displaying the message twice.
          await daemonRequest("desktop_ack_delivery", { client_id: clientId, outbox_message_id: delivery.outbox_message_id, attempt_count: delivery.attempt_count });
          continue;
        }
        delivered.current.add(delivery.outbox_message_id);
        void desktopNotifierRef.current.notify(
          notificationForCompletion(delivery, contextProjects.find((item) => item.project_id === delivery.project_id)?.name || ""),
          desktopNotifications,
        );
        const completedMessage: ChatMessage = {
          id: delivery.conversation_id || delivery.outbox_message_id,
          role: "assistant",
          content: delivery.message,
          created_at: delivery.conversation_created_at || delivery.created_at,
          project_id: delivery.project_id,
          sequence: delivery.conversation_sequence,
        };
        appendMessage(completedMessage);
        await daemonRequest("desktop_ack_delivery", { client_id: clientId, outbox_message_id: delivery.outbox_message_id, attempt_count: delivery.attempt_count });
      }
      if (!isCurrent()) return;
      // A replacement daemon may now offer watches. Finish any acquired
      // deliveries first, then re-negotiate without a second consumer.
      if (daemonChanged && current.legacy) {
        current.retry();
        for (const view of Object.values(viewsRef.current)) if (view.legacy) view.retry();
      }
      await checkOwner(response.active_owner_waiting_message_id, isCurrent);
    } catch (cause) {
      if (isCurrent() && diagnosticBehavior.commitsPollResponses) {
        loseConnection(cause);
        // In partial rollback, disconnecting retires the sibling views
        // that requested polling. Re-establish them from a fresh session.
        if (current.data) current.retry();
      }
    }
  }, [acceptConnection, activityLegacy, pollCursors, applyActivity, historyLegacy, appendMessage, checkOwner, clientId, contextProjects, conversationDay, desktopNotifications, diagnosticBehavior.commitsPollResponses, isAdmin, loseConnection, pollScope, reconcileWidgets, refreshWidgets, user]);
  const poll = useCallback(() => pollRunner.current.run(pollOnce, true), [pollOnce]);

  // Coalesce a command receipt and a simultaneous ready notice. An idle
  // heartbeat never schedules a command or a snapshot.
  const historyReady = !!views.history.data;
  useEffect(() => {
    if (!legacyCycle && session.data && historyReady) void poll();
  }, [legacyCycle, session.data, views.work.data, views.work.legacy, historyReady, poll]);

  useEffect(() => {
    if (legacyCycle || !session.data || !historyReady) return;
    // A request-scoped safety check covers exceptional worker exits, delayed
    // acknowledgements and background work. Stop as soon as it settles.
    if (!views.work.legacy && !ownerConversation?.needsStatusCheck()) return;
    const timer = window.setTimeout(() => void poll(), 3000);
    return () => window.clearTimeout(timer);
  }, [legacyCycle, session.data, historyReady, views.work.legacy, ownerBusySnapshot, ownerConversation, poll]);

  const showOwnerAnswer = useCallback(async (messageId: string) => {
    if (!ownerConversation) return;
    try {
      ownerConversation.adoptReady(messageId);
      setOwnerConversationBusy(true);
      await poll();
      await refreshOwnerRecovery();
    } catch (cause) {
      if (ownerConversationRef.current !== ownerConversation) return;
      ownerConversationNotice.current = cause instanceof Error ? cause.message : "The answer could not be opened.";
      setError(ownerConversationNotice.current);
    }
  }, [ownerConversation, setOwnerConversationBusy, poll, refreshOwnerRecovery]);

  useEffect(() => {
    if (!diagnosticBehavior.startsDaemon) return;
    let cancelled = false;
    let retry: number | undefined;
    const initialize = () => void ensureDaemon().then(async () => {
      if (cancelled) return;
      if (diagnosticBehavior.loadsHistory) {
        const current = await daemonRequest<{ onboarded: boolean; user: { user_id: string } | null }>("current_user");
        if (cancelled) return;
        if (!current.user) throw new Error("Diagnostic history requires an onboarded user");
        const history = await daemonRequest<HistoryResponse>("desktop_conversation_history", {
          user: current.user.user_id,
          project_id: diagnosticProjectId,
          limit: 100,
        });
        if (cancelled) return;
        setUser(current.user.user_id);
        setMessages(desktopHistoryMessages(history, ""));
      } else if (diagnosticMode === "normal") {
        const current = await daemonRequest<{ onboarded: boolean; workspace_configured?: boolean; user: { user_id: string; display_name?: string; role?: string; is_active?: boolean } | null }>("current_user");
        if (cancelled) return;
        setMemberName(current.user?.display_name || current.user?.user_id || "");
        setIsAdmin(isCurrentDesktopAdmin(current));
        setHouseholdEditor(current.user?.role === "admin" || current.user?.role === "owner" ? current.user.user_id : "");
        if (!current.onboarded || !current.user) setModal("onboarding"); else {
          setUser(current.user.user_id);
          if (!current.workspace_configured) { setWorkspaceRequired(true); setSettingsTab("general"); setVisited((value) => new Set([...value, "settings"])); setWorkspace("settings"); }
        }
      }
    }).catch((cause: unknown) => {
      if (cancelled) return;
      if (diagnosticBehavior.commitsPollResponses || diagnosticBehavior.loadsHistory) {
        setError(cause instanceof Error ? cause.message : "Unable to start daemon");
      }
      // Only one startup attempt at a time. A restarting daemon can become
      // ready after the first readiness check without a Desktop relaunch.
      if (diagnosticMode === "normal") retry = window.setTimeout(initialize, 1000);
    });
    initialize();
    return () => {
      cancelled = true;
      window.clearTimeout(retry);
    };
  }, [diagnosticBehavior, diagnosticMode, diagnosticProjectId]);

  useEffect(() => {
    if (diagnosticBehavior.cycle === "render") {
      const timer = window.setInterval(() => forceDiagnosticRender((current) => current + 1), 800);
      return () => window.clearInterval(timer);
    }
    if (!legacyCycle) return;
    const runCycle = diagnosticBehavior.cycle === "ping"
      ? () => pollRunner.current.run(async () => { await daemonRequest("ping").catch(() => undefined); })
      : diagnosticBehavior.cycle === "poll" ? () => pollRunner.current.run(pollOnce) : null;
    if (runCycle) {
      void runCycle();
      const timer = window.setInterval(() => void runCycle(), 800);
      return () => window.clearInterval(timer);
    }
  }, [diagnosticBehavior, legacyCycle, pollOnce]);

  useEffect(() => {
    window.localStorage.setItem("alphonse.desktop.enterToSend", String(enterToSend));
  }, [enterToSend]);

  useEffect(() => {
    setDesktopStyle(readDesktopStyle(window.localStorage, user));
  }, [user]);

  useEffect(() => followDesktopStyle(
    document.documentElement, window.matchMedia("(prefers-color-scheme: dark)"), desktopStyle,
  ), [desktopStyle]);

  const changeDesktopStyle = (next: DesktopStyle) => {
    saveDesktopStyle(window.localStorage, user, next);
    setDesktopStyle(next);
  };

  useEffect(() => {
    window.localStorage.setItem(DESKTOP_NOTIFICATION_PREFERENCES_KEY, JSON.stringify(desktopNotifications));
  }, [desktopNotifications]);

  useEffect(() => {
    const setFocused = (focused: boolean) => { windowFocusedRef.current = focused; };
    const focus = () => setFocused(true);
    const blur = () => setFocused(false);
    window.addEventListener("focus", focus);
    window.addEventListener("blur", blur);
    if (!("__TAURI_INTERNALS__" in window)) return () => {
      window.removeEventListener("focus", focus);
      window.removeEventListener("blur", blur);
    };
    let unlistenFocus: (() => void) | undefined;
    let notificationActionListener: { unregister: () => Promise<void> } | undefined;
    void getCurrentWindow().onFocusChanged(({ payload }) => setFocused(payload)).then((stop) => { unlistenFocus = stop; }).catch(() => undefined);
    void onAction(() => { void getCurrentWindow().show().then(() => getCurrentWindow().setFocus()); }).then((listener) => { notificationActionListener = listener; }).catch(() => undefined);
    return () => {
      window.removeEventListener("focus", focus);
      window.removeEventListener("blur", blur);
      unlistenFocus?.();
      void notificationActionListener?.unregister();
    };
  }, []);

  useEffect(() => {
    if (!user) return;
    void daemonRequest<{ timezone: string }>("timezone_settings", { actor_user_id: user })
      .then((result) => setTimezone(result.timezone || "UTC"))
      .catch(() => setTimezone("UTC"));
  }, [user]);

  useEffect(() => {
    if (!user) return;
    setConversationDay(localDay(timezone));
    void daemonRequest<{ projects: Project[] }>("manageable_projects", { user }).then((result) => setContextProjects(result.projects)).catch(() => setContextProjects([]));
  }, [timezone, user]);

  // A watch-disabled current daemon supplies the same access cutoff on
  // history reads. Invalidate any in-flight reply before asking again.
  const legacyExpiry = useRef<number | undefined>(undefined);
  const guardLegacyHistory = useCallback((history: HistoryResponse) => {
    window.clearTimeout(legacyExpiry.current);
    if (!history.expires_at) return true;
    const at = Date.parse(history.expires_at);
    const expire = () => {
      const delay = at - Date.now();
      if (delay > 0) {
        legacyExpiry.current = window.setTimeout(expire, Math.min(2147483647, delay));
        return;
      }
      invalidateConversationHistory();
      setMessages([]);
      setConversationHasUnseenMessages(true);
    };
    expire();
    return at > Date.now();
  }, [invalidateConversationHistory]);
  useEffect(() => {
    if (!user || !historyLegacy) return;
    const request = ++conversationHistoryRequestRef.current;
    const deletionRevision = conversationDeletionRevision.current;
    conversationHistoryLoadingRef.current = request;
    messagesDuringConversationReloadRef.current.set(request, []);
    setMessages([]);
    void daemonRequest<HistoryResponse>("desktop_conversation_history", { user, local_date: conversationDay, limit: 500, include_private_cards: isAdmin })
      .then(async (history) => {
        if (conversationHistoryRequestRef.current !== request || !guardLegacyHistory(history)) return;
        const pending = messagesDuringConversationReloadRef.current.get(request) || [];
        const refreshed = mergeFreshConversationHistory(desktopHistoryMessages(history, isAdmin ? user : ""), pending,
          history.private_cards_checked === true);
        setMessages(refreshed);
        conversationHistoryLoadingRef.current = 0;
        messagesDuringConversationReloadRef.current.delete(request);
        await markVisibleHistory(user, conversationDay, history);
        if (conversationHistoryRequestRef.current !== request) return;
        if (history.private_cards_checked === true) setWorkLogHistoryRevision((revision) => revision + 1);
        setConversationHasUnseenMessages(conversationDeletionRevision.current !== deletionRevision);
      })
      .catch((cause: unknown) => { if (conversationHistoryRequestRef.current === request) setError(cause instanceof Error ? cause.message : "Conversation history could not be loaded"); })
      .finally(() => { if (conversationHistoryRequestRef.current === request) { conversationHistoryLoadingRef.current = 0; messagesDuringConversationReloadRef.current.delete(request); } });
    return () => {
      window.clearTimeout(legacyExpiry.current);
      messagesDuringConversationReloadRef.current.delete(request);
      ++conversationHistoryRequestRef.current;
      conversationHistoryLoadingRef.current = 0;
      messagesDuringHistoryRefresh.current = null;
    };
  }, [conversationDay, user, isAdmin, historyLegacy, guardLegacyHistory]);

  // Checked history replaces the selected day. Only live arrivals concurrent
  // with this read can extend it. Reading never takes or acknowledges an answer.
  useLayoutEffect(() => {
    if (historyLegacy) return;
    const history = views.history.data;
    if (!history) {
      messagesDuringHistoryRefresh.current = null;
      setMessages([]);
    }
    if (views.history.refreshing) {
      messagesDuringHistoryRefresh.current ??= [];
      return;
    }
    if (!history) return;
    const pending = messagesDuringHistoryRefresh.current ?? [];
    messagesDuringHistoryRefresh.current = null;
    const fresh = desktopHistoryMessages(history, user);
    setMessages(current => refreshCheckedConversationHistory(fresh, current, pending));
    setWorkLogHistoryRevision(revision => revision + 1);
    if (fresh.length) void markVisibleHistory(user, conversationDay, history).catch(() => { /* A later verified read can advance this display cursor. */ });
  }, [historyLegacy, views.history.data, views.history.refreshing, user, conversationDay]);
  useEffect(() => {
    if (historyLegacy || !conversationHasUnseenMessages) return;
    setConversationHasUnseenMessages(false);
    if (viewsRef.current.history.data) void viewsRef.current.history.refresh();
  }, [historyLegacy, conversationHasUnseenMessages]);

  useEffect(() => {
    if (connected && isAdmin && user && historyLegacy) setConversationHasUnseenMessages(true);
    if (!connected) setMessages((current) => {
      const hasProtectedFailure = (message: ChatMessage) =>
        decodePartialReport(message.failure_recovery) || decodeScheduleNotice(message.failure_code, message.schedule_failure);
      return current.some(hasProtectedFailure) ? current.map((message) => hasProtectedFailure(message)
        ? { ...message, failure_recovery: decodePartialReport(message.failure_recovery) ? undefined : message.failure_recovery,
          schedule_failure: undefined, schedule_reply_to: undefined } : message) : current;
    });
  }, [connected, isAdmin, user]);

  useEffect(() => {
    if (!historyLegacy || !connected || !user || !conversationHasUnseenMessages || messagesDuringHistoryRefresh.current
        || conversationHistoryLoadingRef.current) return;
    const request = conversationHistoryRequestRef.current;
    const deletionRevision = conversationDeletionRevision.current;
    const pending: ChatMessage[] = [];
    messagesDuringHistoryRefresh.current = pending;
    void daemonRequest<HistoryResponse>("desktop_conversation_history", { user, local_date: conversationDay, limit: 500, include_private_cards: isAdmin })
      .then(async (history) => {
        if (conversationHistoryRequestRef.current !== request || !guardLegacyHistory(history)) return;
        setMessages((current) => {
          const messages = desktopHistoryMessages(history, isAdmin ? user : "");
          return history.private_cards_checked === true
            ? refreshCheckedConversationHistory(messages, current, pending)
            : mergeFreshConversationHistory(messages, current);
        });
        await markVisibleHistory(user, conversationDay, history);
        if (conversationHistoryRequestRef.current !== request) return;
        messagesDuringHistoryRefresh.current = null;
        if (history.private_cards_checked === true) setWorkLogHistoryRevision((revision) => revision + 1);
        setConversationHasUnseenMessages(conversationDeletionRevision.current !== deletionRevision);
      })
      .catch((cause: unknown) => { if (conversationHistoryRequestRef.current === request) setError(cause instanceof Error ? cause.message : "Conversation history could not be refreshed"); })
      .finally(() => {
        if (messagesDuringHistoryRefresh.current === pending) messagesDuringHistoryRefresh.current = null;
      });
  }, [guardLegacyHistory, historyLegacy, connected, conversationDay, conversationHasUnseenMessages, user, isAdmin, workLogHistoryRevision, diagnosticHistoryRevision]);

  useEffect(() => {
    const element = textareaRef.current;
    if (!element) return;
    element.style.height = "auto";
    element.style.height = `${Math.min(element.scrollHeight, 4 * 22 + 24)}px`;
  }, [prompt, workspace]);

  const activeConversationMessageId = ownerConversation?.isWorking() ? ownerConversation.activeMessageId() : undefined;
  const waitingConversationMessageId = connected ? ownerConversation?.waitingMessageId() : undefined;
  const [draftTask, setDraftTask] = useState<DraftTask>(undefined);
  const [draftNeedsReview, setDraftNeedsReview] = useState(false);
  const selectedFailure = failedReference?.owner === user && prompt.includes(failedReference.quote) ? failedReference : null;
  const command = prompt.trim().split(/\s+/, 1)[0].toLowerCase();
  const [dreamDraft, setDreamDraft] = useState<{ owner: string; id: string }>();
  const validatingDream = useRef(false);
  const dreamDraftCurrent = useRef({ prompt, dreamDraft });
  dreamDraftCurrent.current = { prompt, dreamDraft };
  useEffect(() => {
    if (!dreamDraft) return;
    if (!prompt.trim() || dreamDraft.owner !== user || !isAdmin || !connected) {
      setDreamDraft(undefined);
      setPrompt("");
    }
  }, [prompt, dreamDraft, user, isAdmin, connected]);
  const killSwitchRequested = !dreamDraft && command === "/killswitch" && !selectedFailure;
  const canAttach = connected && ownerOnly && isAdmin && !ownerConversationBusy && !activeConversationMessageId
    && !ownerReplyTarget && !selectedFailure && !dreamDraft && !composerProject && !command.startsWith("/");
  const [sendingMedia, setSendingMedia] = useState(false);
  const media = useConversationMedia(isAdmin ? user : "", workspace === "conversation", canAttach, sendingMedia);
  useEffect(() => stopReading, [user, workspace, connected, isAdmin]);
  const reviewDraft = Boolean(prompt.trim()) && !killSwitchRequested && (draftNeedsReview || draftTaskChanged(draftTask, activeConversationMessageId));
  useEffect(() => {
    if (!prompt.trim()) { setDraftTask(undefined); setDraftNeedsReview(false); }
    else if (draftTask === undefined) setDraftTask(activeConversationMessageId ?? null);
  }, [prompt, draftTask, activeConversationMessageId]);
  useEffect(() => {
    if (failedReference && (failedReference.owner !== user || !prompt.includes(failedReference.quote))) setFailedReference(null);
  }, [failedReference, prompt, user]);

  const changeToolActionLimit = (value: string) => {
    setToolActionLimit(value);
    if (parseOwnerActionLimit(value) === null) return;
    const invalid = ownerActionLimitCopy().invalid;
    if (ownerConversationNotice.current === invalid) ownerConversationNotice.current = "";
    setError((current) => current === invalid ? "" : current);
  };

  const submitPrompt = async (mode: ConversationSendMode | "normal" | "separate", expectedActiveMessageId?: string) => {
    const draftSnapshot = prompt;
    const limitSnapshot = toolActionLimit;
    const value = draftSnapshot.trim();
    if (!killSwitchRequested && (media.blockSend || (media.pending && mode !== "normal"))) return;
    if (!value && !media.attachments.length) return;
    if (dreamDraft && (dreamDraft.owner !== user || !connected || !isAdmin || value.startsWith("/") || mode !== "normal" || ownerReplyTarget || selectedFailure)) {
      setError("Send this suggestion as a new everyday request after other work finishes.");
      return;
    }
    if (killSwitchRequested) {
      media.cancel();
      setPrompt("");
      try {
        const result = await daemonRequest<{ status: string }>("trigger_killswitch", { actor_user_id: user });
        appendMessage({
          id: `killswitch:${crypto.randomUUID()}`,
          role: "assistant",
          content: killSwitchMessages.get(result?.status) ?? "The kill switch result could not be confirmed.",
          created_at: new Date().toISOString(),
          project_id: "",
        });
      } catch (cause) {
        setError(cause instanceof Error ? cause.message : "Kill switch failed");
      }
      return;
    }
    if (mode !== "separate" && !selectedFailure && !ownerReplyTarget && matchingCommands(command).includes(command)) {
      if (limitSnapshot.trim()) {
        setError(ownerActionLimitCopy().newRequest);
        return;
      }
      setPrompt("");
      await runCommand(command);
      return;
    }
    try {
      const liveTask = ownerConversation?.isWorking() ? ownerConversation.activeMessageId() : undefined;
      if (reviewDraft || draftTaskChanged(draftTask, liveTask)) {
        setDraftNeedsReview(true);
        return;
      }
      const messagePrompt = value;
      if (ownerConversation) {
        const maxToolActions = parseOwnerActionLimit(limitSnapshot);
        if (maxToolActions === null) throw new Error(ownerActionLimitCopy().invalid);
        if (maxToolActions !== undefined && (mode === "queue" || mode === "steer")) {
          throw new Error(ownerActionLimitCopy().newRequest);
        }
        if (composerProject) throw new Error("Project conversations are not available in this owner conversation path.");
        const workReply = liveWorkReply.current?.id === ownerReplyTarget ? liveWorkReply.current : undefined;
        if (ownerReplyTarget && (ownerQuestionScope !== user || !ownerQuestions.some((item) =>
          item.message_id === ownerReplyTarget && (!workReply || (item.waiting_for_reply === true
            && item.question === workReply.message && item.question_revision === workReply.revision))))) {
          throw workReply ? new PendingQuestionUnavailableError() : new OwnerQuestionUnavailableError();
        }
        if (!composerDrafts.canSend(messagePrompt, draftSnapshot)) return;
        if (selectedFailure && (mode === "queue" || mode === "steer")) throw new Error("Remove the failed-request reference before steering or queueing. Your draft is preserved.");
        if (ownerReplyTarget && (mode === "queue" || mode === "steer")) throw new Error("Send the reply when the current request finishes, or cancel the reply to continue with this request.");
        if (mode === "queue" || mode === "steer") {
          const activeId = ownerConversation.activeMessageId();
          if (!ownerConversation.isWorking() || !activeId || activeId !== expectedActiveMessageId) throw new Error("The active request changed or finished. Your draft was not sent; review it before sending.");
          await composerDrafts.submit(mode, draftSnapshot, activeId);
          if (ownerConversationRef.current !== ownerConversation) return;
          await poll();
          return;
        }
        if (mode === "separate" && (!expectedActiveMessageId || ownerReplyTarget || selectedFailure)) {
          throw new Error("A separate request cannot use a reply or failed-request reference. Your draft is preserved.");
        }
        if (dreamDraft) {
          if (validatingDream.current) return;
          validatingDream.current = true;
          try {
            await dreamAction(dreamDraft.id, "validate");
          } catch {
            if (dreamDraftCurrent.current.dreamDraft === dreamDraft) {
              setPrompt("");
              setDreamDraft(undefined);
            }
            throw new Error("Couldn’t verify the suggestion. Its draft was removed. Nothing was sent.");
          } finally { validatingDream.current = false; }
          if (ownerConversationRef.current !== ownerConversation || dreamDraftCurrent.current.prompt !== draftSnapshot
            || dreamDraftCurrent.current.dreamDraft !== dreamDraft || ownerConversation.isWorking()) return;
        }
        setOwnerConversationBusy(true);
        const submittedAt = new Date().toISOString();
        if (media.attachments.length) setSendingMedia(true);
        const queued = await ownerConversation.send(messagePrompt, ownerReplyTarget || undefined, selectedFailure?.id,
          mode === "separate" ? expectedActiveMessageId : undefined, maxToolActions, workReply, media.attachments)
          .finally(() => setSendingMedia(false));
        if (ownerConversationRef.current !== ownerConversation) return;
        media.accepted();
        if (dreamDraft) {
          setDreamDraft(undefined);
          void dreamAction(dreamDraft.id, "dismiss").catch(() => setError("Request submitted. Couldn’t dismiss the suggestion."));
        }
        setToolActionLimit((current) => current === limitSnapshot ? "" : current);
        setOwnerClarificationNotice("");
        liveWorkReply.current = undefined;
        setOwnerReplyTarget("");
        setFailedReference((current) => current === selectedFailure ? null : current);
        setOwnerConversationBusy(true);
        setPrompt((current) => current === draftSnapshot ? "" : current);
        const acceptedAt = ownerAcceptedAt(queued.accepted_at, submittedAt);
        const acceptedDay = messageLocalDay(acceptedAt, timezone) || localDay(timezone);
        conversationDayRef.current = acceptedDay;
        setConversationDay(acceptedDay);
        const submitted = [messagePrompt, media.attachments.map(file => "[" + file.name + "]").join("\n")].join("\n\n").trim();
        appendMessage({ id: queued.message_id, role: "user", content: submitted,
          created_at: acceptedAt, project_id: "", source: "desktop" });
        if (media.attachments.some(file => file.mime_type.startsWith("image/"))) setConversationHasUnseenMessages(true);
        setActivity("doing");
        await Promise.all([poll(), ownerReplyTarget ? refreshOwnerQuestions() : undefined]);
        return;
      }
      throw new Error("Conversation is available to the local owner only.");
    } catch (cause) {
      if (ownerConversation && ownerConversationRef.current !== ownerConversation) return;
      const message = cause instanceof Error ? cause.message : "Message could not be queued";
      if (cause instanceof FailedReferenceUnavailableError && selectedFailure) {
        setOwnerConversationBusy(ownerConversation?.hasPending() || false);
        setFailedReferenceError(selectedFailure.id);
        window.requestAnimationFrame(() => failedReferenceRemoveRef.current?.focus());
        return;
      }
      if (cause instanceof PendingQuestionUnavailableError) {
        setOwnerConversationBusy(ownerConversation?.hasPending() || false);
        setOwnerClarificationNotice(message);
        void refreshOwnerQuestions();
        return;
      }
      if (cause instanceof OwnerQuestionUnavailableError) void refreshOwnerQuestions();
      if (ownerConversation) {
        setOwnerConversationBusy(ownerConversation.hasPending());
        ownerConversationNotice.current = message;
      }
      setError(message);
    }
  };

  const runCommand = async (command: string) => {
    if (command === "/project") return openWork({ kind: "manage-project", id: "" });
    if (command === "/integrations") { setSettingsTab("integrations"); return navigate("settings"); }
    if (command === "/model" || command === "/model-provider") { setSettingsTab("model"); return navigate("settings"); }
    if (command === "/agent-config") { setSettingsTab("agent-config"); return navigate("settings"); }
    if (command === "/scheduled-tasks") return openWork({ kind: "manage-schedules", id: "" });
    if (command === "/settings") { setSettingsTab("general"); return navigate("settings"); }
    if (command === "/users") return navigate("household");
    if (command === "/stop") {
      if (window.confirm("Stop the Alphonse daemon?")) await stopDaemon();
      return;
    }
    if (command === "/exit" || command === "/quit") window.close();
  };

  const selectedWidgetData = connected && widgetItem?.member === user ? authorizedWidgets(widgetContext, user).find((row) => row.status === "ready" && row.coordination?.artifactId === widgetItem.artifactId && row.coordination.family === widgetItem.family)?.coordination : undefined;
  const selectedWidgetItem = selectedWidgetData?.items.find((item) => item.id === widgetItem?.itemId);

  const suggestions = useMemo(() => matchingCommands(prompt), [prompt]);
  const availableQuestions: DashboardQuestion[] = connected ? [
    ...(questionsMember === user ? questions
      .filter(question => question.question_id && (!question.respondent_user_id || question.respondent_user_id === user))
      .filter(question => !question.expires_at || Date.parse(question.expires_at) > Date.now())
      .map(question => ({
        id: question.question_id, kind: "task" as const, message: question.message, taskId: question.task_id,
        projectId: question.project_id, context: question.context?.text, expiresAt: question.expires_at, choices: question.choices.map(choice => choice.label), canDismiss: !ownerOnly,
      })) : []),
    ...(isAdmin && ownerQuestionScope === user ? ownerQuestions.filter(question => question.waiting_for_reply === true).map(question => ({
      id: question.message_id, kind: "owner" as const, message: question.question, revision: question.question_revision, canDismiss: true,
    })) : []),
  ] : [];
  const dashboardQuestions = [...new Map(availableQuestions.map(question => [question.id, question])).values()];
  const workAttentionCount = dashboardQuestions.length;
  const openWorkConversation = (day?: string) => {
    setConversationDay(day || localDay(timezone));
    navigate("conversation", workspace === "conversation" ? undefined : "composer");
  };
  const openWorkQuestion = (request: DashboardQuestion) => {
    if (!dashboardQuestions.some(item => item.id === request.id && item.kind === request.kind)
      || (request.expiresAt && !(Date.parse(request.expiresAt) > Date.now()))) return;
    setComposerProject(null);
    setOwnerClarificationNotice("");
    if (request.kind === "owner") {
      liveWorkReply.current = request;
      setOwnerReplyTarget(request.id);
      setFailedReference(null);
      openWorkConversation();
      return;
    }
    const question = questionsMember === user ? questions.find(item => item.question_id === request.id) : undefined;
    if (!question) return;
    liveWorkReply.current = undefined;
    setOwnerReplyTarget("");
    setFailedReference(null);
    questionFocusRef.current = question.question_id;
    setSelectedQuestionContext({ owner: user, id: question.question_id, title: request.title });
    setConversationDay(messageLocalDay(question.created_at, timezone) || localDay(timezone));
    navigate("conversation");
  };
  const dismissWorkQuestion = async (request: DashboardQuestion) => {
    const expectedDaemon = daemonId.current;
    const isCurrent = () => pollScopeRef.current.user === user && daemonId.current === expectedDaemon;
    if (!connectedRef.current || !dashboardQuestions.some(item => item.id === request.id && item.kind === request.kind && item.canDismiss)) {
      throw new Error("This question could not be checked. Refresh your requests and try again.");
    }
    try {
      if (request.kind === "owner") {
        await dismissOwnerQuestion(daemonRequest, request.id);
        if (!isCurrent()) throw new Error("The active daemon changed.");
        ++ownerQuestionGeneration.current;
        setOwnerQuestions(current => current.filter(question => question.message_id !== request.id));
        if (!viewsRef.current.questions.legacy) void refreshOwnerQuestions();
        if (liveWorkReply.current?.id === request.id) liveWorkReply.current = undefined;
        setOwnerReplyTarget(current => current === request.id ? "" : current);
      } else {
        const result = await daemonRequest<{ cancelled: boolean }>("cancel_question", { user, question_id: request.id });
        if (result.cancelled !== true) throw new Error("Cancellation was not confirmed.");
        await poll();
        if (!isCurrent()) throw new Error("The active daemon changed.");
        setQuestions(current => current.filter(question => question.question_id !== request.id));
      }
    } catch {
      throw new Error("Alphonse could not confirm dismissal. You can try again or keep the question pending.");
    }
  };
  const ownerRecoveryReady = connected && ownerRecoveryCheck.user === user && ownerRecoveryCheck.state === "ready";
  const activeSurface = Object.values(surfaces).find((surface) => !surface.surfaceId.startsWith("question:") && !surface.surfaceId.startsWith("task-progress:") && !progressTaskIds.includes(questionTaskId(surface)));
  const timelineRenderVersion = diagnosticBehavior.memoizesTimeline ? 0 : diagnosticRenderTick;
  const questionTaskIds = new Set(questions.map((question) => question.task_id));
  const calendarHistory = useCalendarApprovalHistory({ owner: user, day: conversationDay, timezone,
    active: ownerOnly && isAdmin && connected && workspace === "conversation",
    latest: latestCalendarApproval?.owner === user ? latestCalendarApproval : undefined });
  const hasMcpDraft = messages.some((message) => message.private_reply_owner === user && message.private_mcp_setup_draft);
  const [mcpConnectionSnapshot, setMcpConnectionSnapshot] = useState<{
    owner: string; servers: Pick<McpServer, "endpoint" | "status">[];
  }>({ owner: "", servers: [] });
  useEffect(() => {
    if (!connected || !isAdmin || workspace !== "conversation" || !hasMcpDraft) return;
    let current = true;
    void daemonRequest<{ servers: McpServer[] }>("mcp_management", { action: "list", values: {} })
      .then((result) => { if (current) setMcpConnectionSnapshot({ owner: user, servers: Array.isArray(result?.servers) ? result.servers : [] }); })
      .catch(() => { if (current) setMcpConnectionSnapshot({ owner: user, servers: [] }); });
    return () => { current = false; };
  }, [connected, hasMcpDraft, isAdmin, user, workspace]);
  const activeTimelineMessageId = ownerConversationWorking && messages.some((message) =>
    message.id === activeConversationMessageId && message.role === "user" && !message.private_reply_owner)
    ? activeConversationMessageId : undefined;
  const timelineNodes: ReactNode[] = useMemo(() => buildConversationTimeline(
      messages.filter((message) => !message.private_reply_owner || (isAdmin
        && message.private_reply_owner === user && messageLocalDay(message.created_at, timezone) === conversationDay)),
      progressTaskIds,
      {},
      {},
      Object.keys(archivedProgress),
      Object.fromEntries(progressTaskIds.map((taskId) => {
        const data = (archivedProgress[taskId] || surfaces[`task-progress:${taskId}`])?.dataModel || {};
        return [taskId, { created_at: String(data.request_created_at || data.first_activity_at || ""), sequence: Number(data.request_sequence || 0) }];
      })),
      calendarHistory.receipts,
      isAdmin && connected ? {
        owner: user,
        keepBesideRequest: [
          activeTimelineMessageId, waitingConversationMessageId, activeOwnerReadbackMessageId,
          ...ownerFailures.map(item => item.messageId),
          ...Object.keys(ownerLiveDeferrals.items),
          ...ownerRecoveryItems.filter(item => item.status === "deferred").map(item => item.message_id),
        ],
      } : undefined,
    ).map((item) => {
      if (item.kind === "message") {
        const checkingAction = item.message.id === activeOwnerReadbackMessageId;
        const parkedItem = isAdmin && connected && ownerRecoveryCheck.user === user && ownerRecoveryCheck.state === "ready"
          ? ownerRecoveryItems.find((entry) => entry.message_id === item.message.id && entry.status === "deferred")
          : undefined;
        const verifiedParked = decodeOwnerDeferral(parkedItem);
        const liveParked = isAdmin && connected && ownerLiveDeferrals.conversation === ownerConversation
          ? ownerLiveDeferrals.items[item.message.id] : undefined;
        const parkedWork = liveParked ? { ...liveParked,
          can_abandon: sameOwnerDeferral(liveParked, verifiedParked) && verifiedParked?.can_abandon === true,
        } : verifiedParked;
        const selectedTitle = selectedQuestionContext?.owner === user && item.message.id === `question:${selectedQuestionContext.id}`
          ? selectedQuestionContext.title : undefined;
        const projectName = selectedTitle || contextProjects.find(project => project.project_id === item.message.project_id)?.name || "";
        const recordedRecovery = isAdmin && item.message.role === "user" ? ownerRecoveryItems.find((entry) =>
          entry.message_id === item.message.id && !entry.dismissed && (entry.can_abandon || entry.can_cancel_active
            || ["ready", "deferred", "started_unconfirmed", "action_unconfirmed", "effect_committed",
              "telegram_delivery_unconfirmed", "telegram_reconciliation_required"].includes(entry.status))) : undefined;
        const recovery: OwnerRecoveryItem | undefined = parkedWork ? {
          ...recordedRecovery, ...parkedWork, message_id: item.message.id, prompt: item.message.content,
          status: "deferred", can_cancel_active: false,
        } : recordedRecovery;
        const recoveryNotice = isAdmin && ownerRecoveryNotice?.conversation === ownerConversation
          && ownerRecoveryNotice?.messageId === item.message.id ? ownerRecoveryNotice.text : undefined;
        const requestStatus = (recovery || recoveryNotice) && <OwnerRequestRecovery key="request-status" item={recovery}
          actionsEnabled={ownerRecoveryReady} stopping={ownerRecoveryStopping} notice={recoveryNotice} timezone={timezone}
          onStop={stopOwnerRequest} onShow={showOwnerAnswer} />;
        return <ConversationTimelineEntry workLogPlacement={item.workLogPlacement} requestStatus={requestStatus} parkedWork={parkedWork} checkingAction={checkingAction} waitingForSource={item.message.id === waitingConversationMessageId} key={item.key} message={item.message} questions={questions} user={user} timezone={timezone} onDone={poll} projectName={projectName} memoize={diagnosticBehavior.memoizesMessages} renderMarkdown={!diagnosticBehavior.plainTextMessages} failures={ownerFailures} showFailureRecovery={isAdmin} showPartialReport={isAdmin && connected} availableOwnerQuestions={isAdmin && ownerQuestionScope === user && !ownerConversationBusy ? ownerQuestions : undefined} onReplyToScheduleQuestion={(id) => { selectOwnerReply(id); textareaRef.current?.focus(); }} onReviewSchedules={isAdmin ? () => openWork({ kind: "manage-schedules", id: "" }) : undefined} workLogRequest={isAdmin && connected ? daemonRequest : undefined} workLogHistoryRevision={workLogHistoryRevision} active={item.message.id === activeTimelineMessageId} activityStartedAt={activityStartedAt} onDraftQuestion={isAdmin ? (id, content, createdAt) => { liveWorkReply.current = undefined; setOwnerReplyTarget(""); setOwnerClarificationNotice(""); setFailedReferenceError(""); setFailedReference({ owner: user, id, quote: quotedRequestText(content), createdAt }); setPrompt((current) => draftQuestionAboutRequest(current, content)); window.requestAnimationFrame(() => textareaRef.current?.focus()); } : undefined} onReviewRecovery={recovery ? (id) => { focusOwnerRecovery(id); } : undefined} onOpenModelSettings={isAdmin ? () => { setSettingsTab("model"); navigate("settings"); } : undefined} onOpenOutlookSettings={isAdmin ? () => { setOutlookSettingsRequested(true); setSettingsTab("integrations"); navigate("settings", "outlook-settings"); } : undefined} diagnosticPending={diagnosticActivation(item.message.integration_diagnostic?.action)?.pending}
          diagnosticUnavailable={diagnosticActivation(item.message.integration_diagnostic?.action)?.unavailable}
          onDiagnosticAction={isAdmin && connected ? (receipt, action) => { void activateDiagnostic(item.message.id, receipt, action); } : undefined}
          onCancelDiagnostic={isAdmin && connected ? action => { void cancelDiagnostic(action).catch(refreshDiagnosticHistory); } : undefined}
          onOpenGmailSettings={isAdmin ? () => { setGmailDiagnosticTarget(undefined); gmailReturnMessageId.current = item.message.id; setGmailSettingsOwner(user); setOutlookSettingsRequested(false); setMcpSetupRequest(undefined); setIntegrationsOverviewRevision(revision => revision + 1); setSettingsTab("integrations"); navigate("settings", "gmail-settings"); } : undefined} mcpConnectionStatus={mcpConnectionSnapshot.owner === user ? mcpConnectionSnapshot.servers.find((server) => server.endpoint === item.message.private_mcp_setup_draft?.endpoint)?.status : undefined} onManageMcp={isAdmin ? () => { setMcpSetupRequest(undefined); setOutlookSettingsRequested(false); setIntegrationsOverviewRevision((revision) => revision + 1); setSettingsTab("integrations"); navigate("settings"); } : undefined} onOpenMcpSetup={isAdmin ? (draft) => { mcpReturnMessageId.current = item.message.id; setMcpSetupRequest({ endpoint: draft.endpoint, displayName: draft.display_name, requestId: crypto.randomUUID(), owner: user }); setSettingsTab("integrations"); navigate("settings"); } : undefined} onFailureDismissedChange={(messageId, dismissed) => updateOwnerFailures((current) => current.map((entry) => entry.messageId === messageId ? { ...entry, dismissed } : entry))} />;
      }
      if (item.kind === "calendar-receipt") {
        return <CalendarApprovalCard key={item.key} receipt={item.receipt} timezone={timezone} latest={calendarHistory.latest} onFocused={calendarApprovalFocused} />;
      }
      const archivedSurface = archivedProgress[item.taskId];
      const surface = archivedSurface || surfaces[`task-progress:${item.taskId}`];
      return surface ? <TaskProgressBubble key={item.key} surface={surface} archived={Boolean(archivedSurface)} connected={connected} timezone={timezone} /> : null;
    }), [activateDiagnostic, cancelDiagnostic, diagnosticActivation, refreshDiagnosticHistory, selectOwnerReply, archivedProgress, calendarApprovalFocused, calendarHistory.receipts, calendarHistory.latest, clientId, connected, contextProjects, conversationDay, diagnosticBehavior.memoizesMessages, diagnosticBehavior.plainTextMessages, mcpConnectionSnapshot, messages, ownerConversation, ownerConversationBusy, ownerQuestions, ownerQuestionScope, ownerFailures, ownerLiveDeferrals, ownerRecoveryCheck, ownerRecoveryItems, ownerRecoveryNotice, ownerRecoveryReady, ownerRecoveryStopping, stopOwnerRequest, showOwnerAnswer, activeTimelineMessageId, activityStartedAt, waitingConversationMessageId, activeOwnerReadbackMessageId, isAdmin, poll, progressTaskIds, questionTaskIds, questions, selectedQuestionContext, surfaces, timelineRenderVersion, timezone, user, workLogHistoryRevision]);

  useEffect(() => {
    if (workspace !== "conversation" || !questionFocusRef.current) return;
    const target = Array.from(workspaceHostRef.current?.querySelectorAll<HTMLElement>("[data-question-id]") || [])
      .find((element) => element.dataset.questionId === questionFocusRef.current);
    if (!target) return; // A different day may still be loading.
    questionFocusRef.current = "";
    target.scrollIntoView?.({ block: "center" });
    target.focus({ preventScroll: true });
  }, [timelineNodes, workspace]);

  return (
    <main data-settings-section={workspace === "settings" ? settingsTab : undefined} className={`app-shell desktop-shell ${sidebarCollapsed && workspace !== "settings" ? "sidebar-collapsed" : ""} ${atHandOpen && workspace !== "work" ? "at-hand-open" : ""} ${workspace === "settings" ? "settings-active" : ""} ${workspace === "work" ? "work-dashboard-active" : ""} ${mascotMotion ? "" : "mascot-motion-off"}`}>
      <aside className="sidebar" aria-label="Alphonse navigation">
        <div className="brand">
          <div className="brand-avatar" title={`Alphonse: ${currentAvatarStateLabel}`}>
            <SkillMascot user={user} state={currentAvatarState} context={mascotContext} />
            {currentAvatarState === "disconnected" && <span className="brand-avatar-status">Disconnected</span>}
          </div>
          <span className="brand-name">Alphonse</span>
          <button className="collapse-toggle" type="button" onClick={() => setSidebarCollapsed((value) => !value)} aria-label={sidebarCollapsed ? "Expand sidebar" : "Collapse sidebar"}>{sidebarCollapsed ? <ChevronRight aria-hidden="true" /> : <ChevronLeft aria-hidden="true" />}</button>
        </div>
        <label className="sidebar-search" hidden={workspace === "settings"}><Search aria-hidden="true" /><input aria-label="Find a workspace or project" placeholder="Find a workspace…" value={navigationQuery} onChange={event => setNavigationQuery(event.target.value)} /><button type="button" aria-label="Clear navigation search" hidden={!navigationQuery} onClick={() => setNavigationQuery("")}><X aria-hidden="true" /></button></label>
        <nav className="shell-navigation" aria-label={workspace === "settings" ? "Settings navigation" : "Workspaces"}>
          {workspace === "settings" ? <>
            <button disabled={workspaceRequired} title="Back to Alphonse" onClick={closeSettings}><ChevronLeft /><span>Back to Alphonse</span></button>
            <p className="sidebar-section-label">Settings</p>
            {SETTINGS_SECTIONS.filter(([id]) => (!workspaceRequired || id === "general") && canOpenSettingsSection(id, isAdmin, canEditHousehold)).map(([id, label]) => {
              const Icon = SETTINGS_ICONS[id];
              const group = id === (canEditHousehold ? "household-profile" : "members") ? "Household"
                : id === "member-preferences" ? "Personal" : id === "integrations" ? "Connections and tools" : undefined;
              return <div key={id}>
                {group && <p className="sidebar-section-label">{group}</p>}
                <button type="button" title={label} className={["tools", "automations", "model", "system-one"].includes(id) ? "settings-advanced-link" : undefined} aria-current={settingsTab === id ? "page" : undefined} onClick={() => { setSettingsTab(id); navigate("settings"); }}><Icon /><span>{label}</span></button>
              </div>;
            })}
          </> : <>
            <p className="sidebar-section-label">Your household</p>
            {([["conversation", "Conversation", MessageCircle, "chat"], ["household", "Household", House, "home"], ["work", "Alphonse’s work", BriefcaseBusiness, "work"]] as const)
              .filter(([, label]) => workspace === "work" || label.toLowerCase().includes(navigationQuery.trim().toLowerCase()))
              .map(([id, label, Icon, approvedIcon]) => <button key={id} title={label} className={id === "work" ? "work-navigation-link" : undefined}
                aria-label={id === "work" && workAttentionCount > 0 ? `${label}, ${workAttentionCount} ${workAttentionCount === 1 ? "item needs" : "items need"} your input` : label}
                aria-current={workspace === id ? "page" : undefined} onClick={() => navigate(id)}>
                {workspace === "work" ? <WorkDashboardIcon name={approvedIcon} /> : <Icon />}<span>{label}</span>
                {id === "work" && workAttentionCount > 0 && <small className="work-navigation-count" aria-hidden="true">{workAttentionCount}</small>}
              </button>)}
            {workspace !== "work" && commitments.risks > 0 && <button type="button" className="cr-nav"
              title="Review missed or at-risk commitments" aria-label={`Review missed or at-risk commitments (${commitments.risks})`}
              onClick={() => openWork({ kind: "commitments" })}><WorkDashboardIcon name="flag" /><span>Check commitments</span><small className="work-navigation-count" aria-hidden="true">{commitments.risks}</small></button>}
            {workspace !== "work" && <div className="in-progress-projects"><small>In progress</small>{contextProjects.filter((item) => item.status === "active" && !item.is_system_home && item.name.toLowerCase().includes(navigationQuery.trim().toLowerCase())).map((item) => <button key={item.project_id} title={item.name} onClick={() => openWork({ kind: "project", id: item.project_id })}><i className="project-status-dot" aria-hidden="true" /><span>{item.name}</span></button>)}</div>}
          </>}
          {isAdmin && user && !workspaceRequired && <OwnerTimers pendingRef={setPendingTarget} key={user} owner={user} timezone={timezone}
            widgetTarget={reminderWidgetTarget} onConversation={at => {
              if (atHandOpen) changeDrawer({ type: "visibility", open: false });
              openWorkConversation(messageLocalDay(at, timezone));
            }}
            connected={connected && ownerOnly} preferences={desktopNotifications} />}
        </nav>
        <div className="sidebar-bottom">
          <button className="sidebar-settings" title="Settings" aria-current={workspace === "settings" ? "page" : undefined} onClick={() => navigate("settings")}><Settings /><span>Settings</span></button>
          <div className="agent-status" role="status"><i className={connected ? "connected" : "disconnected"} aria-hidden="true" /><span>{connected ? `Connected locally · ${currentAvatarStateLabel}` : "Disconnected"}</span></div>
          <div className="sidebar-profile" aria-label="Current member"><span className="member-initials" aria-hidden="true">{workspace === "work" ? ownerInitials(memberName || user || "?") : (memberName || user || "?").slice(0, 1).toLocaleUpperCase()}</span><div><strong>{memberName || user || "Local household"}</strong><small>Personal view</small>{isAdmin && <small>Administrator</small>}</div></div>
        </div>
      </aside>
      <div className="workspace-host" ref={workspaceHostRef}>
        {workspace !== "work" && <div className="shell-toolbar"><div className="workspace-breadcrumb"><span>Personal view</span><ChevronRight aria-hidden="true" /><strong>{workspace === "settings" ? "Settings" : workspace === "household" ? "Household" : "Conversation"}</strong></div><button ref={drawerToggleRef} aria-label="Toggle At hand" aria-controls="at-hand" aria-expanded={atHandOpen} disabled={!user} onClick={() => changeDrawer({ type: "visibility", open: !atHandOpen })}>{atHandOpen ? <PanelRightClose /> : <PanelRightOpen />} At hand</button></div>}
        <div className="workspace-alerts">
          <OwnerReminders key={`${user}:${reminderDaemon}`} request={daemonRequest} active={isAdmin && connected && ownerOnly}
            ownerId={user} pendingTarget={pendingTarget} managementTarget={reminderRecoveryTarget} />
          <OwnerScheduledResults key={`scheduled:${user}`} ownerId={user} request={daemonRequest} active={isAdmin && connected}
            onPresented={appendMessage} onReplacement={replaceScheduledMessage} />
        </div>
        <section className="workspace-panel" tabIndex={-1} aria-label="Conversation workspace" hidden={workspace !== "conversation"}>
        <section className="conversation">
        <header className="topbar">
          <div className="topbar-project"><p className="eyebrow">Main conversation</p><h1>Conversation</h1></div>
          <div className="conversation-day-controls" aria-label="Conversation day history">
            <button type="button" aria-label="Previous day" onClick={() => setConversationDay((day) => shiftDay(day, -1))}>‹</button>
            <input aria-label="Conversation date" type="date" value={conversationDay} max={localDay(timezone)} onChange={(event) => event.target.value && setConversationDay(event.target.value)} />
            <button type="button" aria-label="Next day" disabled={conversationDay >= localDay(timezone)} onClick={() => setConversationDay((day) => shiftDay(day, 1))}>›</button>
            {conversationDay !== localDay(timezone) && <button type="button" onClick={() => setConversationDay(localDay(timezone))}>Today</button>}
          </div>
        </header>
        {error && <div className="error" role="alert">{error}</div>}
        <div id="conversation-timeline" className="timeline" ref={timelineRef} tabIndex={-1} aria-live="polite" onScroll={rememberPosition}>
          {views.history.failed && <p role="status" className="composer-hint">Conversation history is unavailable.{" "}
            <button type="button" onClick={views.history.retry}>Retry history</button></p>}
          {(historyLegacy || views.history.data) && <ReadingOwner.Provider value={user}>{timelineNodes}</ReadingOwner.Provider>}
          {isAdmin && ownerRecoveryReady && ownerRecoveryItems.filter(item => item.message_id.startsWith("scheduled_task_")
            && (messageLocalDay(item.reminder_due_at, timezone) === conversationDay
              || (!item.dismissed && conversationDay === localDay(timezone)))).map(item =>
            <ReminderDeliveryNotice key={item.message_id} item={item} timezone={timezone}
              request={daemonRequest} refresh={refreshOwnerRecovery} />)}
          {calendarHistory.truncated && <p>Showing the latest 100 Calendar approvals for this day.</p>}
          {ownerConversationWorking && !activeTimelineMessageId && conversationDay === localDay(timezone) && <ConversationActivity startedAt={activityStartedAt} />}
          {isAdmin && connected && workspace === "conversation" && conversationDay === localDay(timezone) &&
            <DreamSuggestions key={`dream:${user}`} draftId={dreamDraft?.id}
              blocked={!!(prompt || media.pending || ownerReplyTarget || composerProject || activeConversationMessageId || ownerConversationBusy || dreamDraft)}
              onWithdraw={() => { setPrompt(""); setDreamDraft(undefined); setError("This suggestion is no longer available. Its draft was removed."); }}
              onDraft={(id, draft) => {
                setDreamDraft({ owner: user, id });
                setPrompt(draft);
                window.requestAnimationFrame(() => textareaRef.current?.focus());
              }} />}
          <OwnerContinuation key={user} request={daemonRequest} active={isAdmin && connected && ownerContinuationAvailable && conversationDay === localDay(timezone)} />
        </div>
        <CalendarEditReviews key={`calendar-edit:${user}`} timezone={timezone} active={ownerOnly && isAdmin && connected && workspace === "conversation" && conversationDay === localDay(timezone)}
          onSaved={approval => setLatestCalendarApproval({ ...approval, owner: user })} />
        <section className="input-dock">
          {ownerOnly && isAdmin && ownerConversationWorking && workspace === "conversation"
            && conversationDay === localDay(timezone) && activeConversationMessageId
            && <OwnerGmailApprovals key={`gmail-approval:${user}:${activeConversationMessageId}`} request={daemonRequest} />}
          <div className="composer-support" tabIndex={0} aria-label="Request context">
          {activeSurface && (
            <A2uiSurfaceView surface={activeSurface} clientId={clientId} user={user} onDone={poll} onDismiss={dismissScheduledSurface} onAction={(result) => { if (result.action === "view_scheduled_task" && typeof result.scheduled_task_id === "string") { dismissScheduledSurface(activeSurface.surfaceId); openWork({ kind: "schedule", id: result.scheduled_task_id }); } }} />
          )}
          {activeConversationMessageId && !connected && <p className="conversation-active-task" role="status">Connection lost. The status of this request is unknown until Alphonse reconnects.</p>}
          {views.questions.failed && <p className="composer-hint" role="status">Questions could not be checked. <button type="button" onClick={views.questions.retry}>Retry questions</button></p>}
          {views.work.failed && <p className="composer-hint" role="status">Saved drafts and follow-ups are unavailable. <button type="button" onClick={views.work.retry}>Retry saved work</button></p>}
          {session.failed && <p className="composer-hint" role="status">Desktop session is unavailable. <button type="button" onClick={session.retry}>Retry session</button></p>}
          {views.activity.failed && <p className="composer-hint" role="status">Task progress is unavailable. <button type="button" onClick={views.activity.retry}>Retry activity</button></p>}
          {isAdmin && composerDrafts.notice && <p className="composer-hint" role="alert">{composerDrafts.notice}</p>}
          {isAdmin && <OwnerComposerMessages user={user} drafts={composerDrafts.drafts} prompt={prompt} mediaPending={media.pending}
            steering={steering} followups={ownerFollowups}
            onCheck={draft => { void composerDrafts.check(draft).then(() => poll()); }}
            onRestore={draft => { setPrompt(draft.prompt); textareaRef.current?.focus(); }}
            onDelete={draft => { void daemonRequest("experimental_owner_composer_delete", {id: draft.id}).then(() => poll()).catch(() => setError("The saved draft could not be deleted.")); }}
            onRemoveUpdate={id => { void daemonRequest("experimental_owner_steer_remove", {id}).then(() => poll()).catch(() => setError("This request or a follow-up may still need the update.")); }}
            onRemoveFollowup={id => { void daemonRequest("experimental_owner_followup_remove", {id}).then(() => poll()).catch(() => setError("The follow-up could not be removed. Check its status.")); }} />}
          {selectedFailure && <FailedReferenceNotice id={selectedFailure.id} createdAt={selectedFailure.createdAt} timezone={timezone} unavailable={failedReferenceError === selectedFailure.id} removeRef={failedReferenceRemoveRef} onRemove={() => { setFailedReference(null); setFailedReferenceError(""); textareaRef.current?.focus(); }} />}
          {isAdmin && ownerQuestionScope === user && !ownerReplyTarget && <OwnerQuestionSelector questions={ownerQuestions} selectedId="" disabled={ownerConversationBusy}
            onSelect={selectOwnerReply} />}
          {isAdmin && ownerClarificationNotice && <p className="composer-hint" role="status">{ownerClarificationNotice}</p>}
          {isAdmin && ownerReplyTarget && <OwnerQuestionSelector questions={ownerQuestionScope === user ? ownerQuestions : []} selectedId={ownerReplyTarget}
            pendingQuestion={liveWorkReply.current?.id === ownerReplyTarget ? liveWorkReply.current : undefined} disabled={ownerConversationBusy}
            onSelect={() => { liveWorkReply.current = undefined; setOwnerReplyTarget(""); setOwnerClarificationNotice(""); textareaRef.current?.focus(); }} />}
          </div>
          <ConversationComposer media={isAdmin && ownerOnly ? media : undefined} prompt={prompt} task={activeConversationMessageId}
            actionLimit={ownerConversation && (!activeConversationMessageId || toolActionLimit.trim()
              || ownerConversation.canSendSeparateRequest(activeConversationMessageId))
              ? { value: toolActionLimit, onChange: changeToolActionLimit } : undefined}
            waitingTask={waitingConversationMessageId !== undefined && waitingConversationMessageId === activeConversationMessageId}
            canSendSeparateRequest={connected && !ownerReplyTarget && !selectedFailure
              && ownerConversation?.canSendSeparateRequest(activeConversationMessageId)}
            mode={conversationSendMode} enterToSend={enterToSend} reviewDraft={reviewDraft} killSwitchRequested={killSwitchRequested} textareaRef={textareaRef} commandMenuRef={commandMenuRef} suggestions={suggestions} commands={DESKTOP_COMMANDS} context={composerProject ? <>Project: {composerProject.name} <button type="button" onClick={() => setComposerProject(null)} aria-label="Remove project from next message">×</button></> : "Everyday assistant"} suggestion={<ConversationSuggestion request={daemonRequest} task={workspace === "conversation" && connected && !reviewDraft ? activeConversationMessageId : undefined} prompt={prompt} user={user} defaultMode={conversationSendMode} onSend={(mode, task) => void submitPrompt(mode, task)} />} onChange={(value) => { if (!prompt.trim() && value.trim()) setDraftTask(activeConversationMessageId ?? null); setPrompt(value); }} onSend={(mode, task) => void submitPrompt(mode, task)} onReview={() => { const current = ownerConversation?.isWorking() ? ownerConversation.activeMessageId() : undefined; setDraftTask(current ?? null); setDraftNeedsReview(false); textareaRef.current?.focus(); }} />
          <div className="composer-support" tabIndex={0} aria-label="Conversation notices">
          {(historyLegacy || views.history.data) && ownerConversationBusy && ownerConversation && <OwnerConversationRecoveryNotice state={ownerConversation.blockingState()} retrying={ownerAcknowledgementRetrying} onRetry={() => void retryOwnerAcknowledgement()} />}
          {isAdmin && !ownerWorkerReady && <p className="composer-hint" role="status">{ownerUnavailableMessage(ownerBlockingReason)}</p>}
          </div>
        </section>
        </section></section>
        {visited.has("household") && <section className="workspace-panel" tabIndex={-1} aria-label="Household workspace" hidden={workspace !== "household"}>
          <HouseholdWorkspace key={user} user={user} active={workspace === "household"} connected={connected} isAdmin={isAdmin}
            onProject={(id) => openWork({ kind: "project", id })} onAgenda={(id) => openWork(id ? { kind: "schedule", id } : undefined)}
            onConversation={openWorkConversation} onQuestions={() => openWork({ kind: "attention" })}
            onMembers={() => { setSettingsTab("members"); navigate("settings"); }} />
        </section>}
        {visited.has("work") && <section className="workspace-panel work-dashboard-workspace" tabIndex={-1} aria-label="Alphonse’s work workspace" hidden={workspace !== "work"}>
          <WorkDashboard key={user} active={workspace === "work"} connected={connected} actor={user} memberName={memberName} timezone={timezone}
            onOpenIntegrations={isAdmin ? channel => {
              setGmailSettingsOwner("");
              setMcpSetupRequest(undefined);
              setOutlookSettingsRequested(false);
              setIntegrationsOverviewRevision(revision => revision + 1);
              setSettingsTab("integrations");
              navigate("settings", channel === "Telegram" ? "telegram-settings" : undefined);
            } : undefined}
            commitments={commitments.scope ? commitments : undefined} ownerRemindersEnabled={isAdmin && ownerOnly} questions={dashboardQuestions}
            questionsReady={connected && questionsMember === user && (!ownerOnly || ownerQuestionScope === user)}
            destination={workDestination?.actor === user ? workDestination : undefined}
            onAsk={() => { liveWorkReply.current = undefined; setOwnerReplyTarget(""); setOwnerClarificationNotice(""); setFailedReference(null); setComposerProject(null); openWorkConversation(); }} onConversation={openWorkConversation}
            onQuestion={openWorkQuestion} onDismissQuestion={dismissWorkQuestion} onRefreshQuestions={() => { void poll(); if (isAdmin) void refreshOwnerQuestions(); }}
            renderScheduleManager={(id, close, changed, review, checksAvailable) => <>
              <ScheduleManager key={id} checksAvailable={checksAvailable} review={review} ownerOnly={ownerOnly} recoveryItems={commitments.data?.items} actorUserId={user} initialTaskId={id} embedded onClose={close} onChanged={changed} />
              {isAdmin && ownerOnly && <div ref={setReminderRecoveryTarget} />}
            </>}
            renderProjectManager={(id, close, changed, checksAvailable) => <ProjectsWorkspace key={id} checksAvailable={checksAvailable} active user={user} initialProjectId={id} onClose={() => { close(); changed(); }}
              onAgenda={(id) => { if (id) openWork({ kind: "schedule", id }); else close(); }} onConversation={openWorkConversation}
              onDelegate={(project) => { setComposerProject({ id: project.project_id, name: project.name }); openWorkConversation(); }}
              onQuestions={() => openWork({ kind: "attention" })} />}
            widgetDetail={widgetItem?.member === user && <section className="card widget-item-detail" aria-label="Widget item details"><button type="button" onClick={() => setWidgetItem(undefined)}>Close item</button><h2>Selected item</h2>{selectedWidgetData && selectedWidgetItem ? <CoordinationList data={{ ...selectedWidgetData, items: [selectedWidgetItem] }} timezone={timezone} onAgenda={() => setWidgetItem(undefined)} onWork={() => { setWidgetItem(undefined); openWork({ kind: "tasks" }); }} onRequest={(draft) => { setPrompt((current) => appendWidgetDraft(current, draft)); openWorkConversation(); }} /> : <p role="status">Item unavailable. Refresh the source or check access.</p>}</section>} />
        </section>}
      {visited.has("settings") && <section className="workspace-panel" tabIndex={-1} aria-label="Settings workspace" hidden={workspace !== "settings"}><SettingsWorkspace key={user} active={workspace === "settings"} isAdmin={isAdmin} canEditHousehold={canEditHousehold} onRefreshHouseholdEditor={refreshHouseholdEditor} user={user} initialTab={settingsTab} workspaceRequired={workspaceRequired} enterToSend={enterToSend} conversationSendMode={conversationSendMode} onConversationSendModeChange={changeConversationSendMode} desktopStyle={desktopStyle} desktopNotifications={desktopNotifications} onDesktopStyleChange={changeDesktopStyle} onDesktopNotificationsChange={setDesktopNotifications} onEnterToSendChange={setEnterToSend} onTimezoneChange={setTimezone} onWorkspaceConfigured={() => setWorkspaceRequired(false)} onTestDesktopNotification={() => void desktopNotifierRef.current.notify({ id: `test:${Date.now()}`, title: "Alphonse test alert", body: "Desktop notifications are ready." }, { ...desktopNotifications, onlyWhenUnfocused: false })} mascotMotion={mascotMotion} onMascotMotionChange={setMascotMotion} onNavigate={setSettingsTab} onWidgets={() => setWidgetCatalogOpen(true)} outlookRequested={outlookSettingsRequested} onOutlookOpened={onOutlookOpened} gmailRequested={gmailSettingsOwner === user && Boolean(user)} onGmailOpened={onGmailOpened} diagnosticTarget={connected && isAdmin && gmailDiagnosticTarget?.owner === user ? gmailDiagnosticTarget : undefined} onCompleteDiagnostic={checkDiagnosticMaintenance} onReturnDiagnostic={returnFromDiagnosticSettings} integrationsOverviewRevision={integrationsOverviewRevision} mcpSetupRequest={isAdmin && mcpSetupRequest?.owner === user ? mcpSetupRequest : undefined} onCancelMcpSetup={() => { setMcpSetupRequest(undefined); navigate("conversation", "mcp-setup-review"); }} onConversation={() => navigate("conversation", "composer")} onClose={closeSettings} /></section>}
      </div>
      {widgetCatalogOpen && <WidgetCatalogDialog state={drawer} act={changeDrawer} member={user} onClose={() => setWidgetCatalogOpen(false)} />}
      <AtHandDrawer reminderTarget={isAdmin && ownerOnly ? setReminderWidgetTarget : undefined} activityMember={activityMember} queueSamples={queueHistory} state={{ ...drawer, open: atHandOpen && workspace !== "work" }} act={changeDrawer}
        member={user} connected={connected} questionCount={dashboardQuestions.length} questionsMember={questionsMember}
        onAttention={() => openWork({ kind: "attention" })} onAgenda={(id) => openWork(id ? { kind: "schedule", id } : undefined)}
        toggleRef={drawerToggleRef} saveFailed={drawerSaveFailed} widgetContext={widgetContext} timezone={timezone}
        onItem={(artifactId, itemId, family) => { setWidgetItem({ member: user, artifactId, itemId, family }); openWork(); }}
        onWork={(id, taskId) => openWork(taskId ? { kind: "task", id: taskId } : id ? { kind: "project", id } : { kind: "tasks" })}
        onRequest={(draft) => { setPrompt((current) => appendWidgetDraft(current, draft)); openWorkConversation(); }} />
      {modal === "onboarding" && <OnboardingModal onComplete={(next) => { setUser(next); setIsAdmin(true); setWorkspaceRequired(false); setModal(null); void poll(); }} />}
    </main>
  );
}

function ModalFrame({ title, children, tabs, className = "", embedded = false, onClose }: { title: string; children: ReactNode; tabs?: ReactNode; className?: string; embedded?: boolean; onClose: () => void }) {
  if (embedded) return <section className={`modal embedded-workspace ${className}`}><header><h2>{title}</h2><button onClick={onClose}>← Back</button></header>{tabs && <div className="modal-tabs">{tabs}</div>}<div className="modal-content">{children}</div></section>;
  return <div className="modal-backdrop" role="presentation"><section className={`modal ${className}`} role="dialog" aria-modal="true" aria-label={title}><header><h2>{title}</h2><button onClick={onClose}>Close</button></header>{tabs && <div className="modal-tabs">{tabs}</div>}<div className="modal-content">{children}</div></section></div>;
}

function OnboardingModal({ onComplete }: { onComplete: (userId: string) => void }) {
  const [name, setName] = useState(""); const [root, setRoot] = useState(""); const [error, setError] = useState("");
  const save = async () => { try { const result = await daemonRequest<{ admin_user: { user_id: string } }>("onboard", { display_name: name, workspace_root: root }); onComplete(result.admin_user.user_id); } catch (cause) { setError(cause instanceof Error ? cause.message : "Onboarding failed"); } };
  const chooseRoot = async () => { try { const selected = await openFileDialog({ title: "Choose Alphonse Workspace", multiple: false, directory: true }); if (typeof selected === "string") setRoot(selected); } catch (cause) { setError(cause instanceof Error ? cause.message : "Folder picker could not be opened."); } };
  return <ModalFrame title="Set up Alphonse" onClose={() => undefined}><p>Create the local administrator and choose Alphonse’s Workspace directory. This is the root for users, projects, skills, and agent configuration.</p><label>Workspace directory</label><div className="workspace-picker"><input aria-label="Selected Workspace directory" readOnly value={root} placeholder="Choose a folder in Finder" /><button type="button" onClick={() => void chooseRoot()}>Choose folder…</button></div><label>Your name<input value={name} onChange={(event) => setName(event.target.value)} placeholder="Your name" /></label><button disabled={!name.trim() || !root.trim()} onClick={() => void save()}>Create administrator</button><p>{error}</p></ModalFrame>;
}

function SettingsWorkspace({ active, isAdmin, canEditHousehold, onRefreshHouseholdEditor, user, initialTab, workspaceRequired, enterToSend, conversationSendMode, onConversationSendModeChange, desktopStyle, desktopNotifications, onDesktopStyleChange, onDesktopNotificationsChange, onEnterToSendChange, onTimezoneChange, onWorkspaceConfigured, onTestDesktopNotification, onNavigate, onWidgets, mascotMotion, onMascotMotionChange, outlookRequested, onOutlookOpened, gmailRequested, onGmailOpened, diagnosticTarget, onCompleteDiagnostic, onReturnDiagnostic, integrationsOverviewRevision, mcpSetupRequest, onCancelMcpSetup, onConversation, onClose }: { active: boolean; isAdmin: boolean; canEditHousehold: boolean; onRefreshHouseholdEditor: () => Promise<void>; user: string; initialTab: SettingsTab; workspaceRequired: boolean; enterToSend: boolean; conversationSendMode: ConversationSendMode; onConversationSendModeChange: (mode: ConversationSendMode) => void; desktopStyle: DesktopStyle; desktopNotifications: DesktopNotificationPreferences; onDesktopStyleChange: (value: DesktopStyle) => void; onDesktopNotificationsChange: (value: DesktopNotificationPreferences) => void; onEnterToSendChange: (value: boolean) => void; onTimezoneChange: (value: string) => void; onWorkspaceConfigured: () => void; onTestDesktopNotification: () => void; onNavigate: (tab: SettingsTab) => void; onWidgets: () => void; mascotMotion: boolean; onMascotMotionChange: (enabled: boolean) => void; outlookRequested: boolean; onOutlookOpened: () => void; gmailRequested: boolean; onGmailOpened: () => void; diagnosticTarget?: DiagnosticSettingsTarget; onCompleteDiagnostic?: (actionId: string) => void; onReturnDiagnostic?: () => void; integrationsOverviewRevision: number; mcpSetupRequest?: McpSetupRequest; onCancelMcpSetup?: () => void; onConversation: () => void; onClose: () => void }) {
  const [root, setRoot] = useState(""); const [timezone, setTimezone] = useState("UTC"); const [mirrorAutomationMessages, setMirrorAutomationMessages] = useState(false); const [notice, setNotice] = useState(""); const [workspaceNotice, setWorkspaceNotice] = useState(""); const [savingWorkspace, setSavingWorkspace] = useState(false); const tab = workspaceRequired ? "general" : initialTab;
  const [overviewRevision, setSettingsOverviewRevision] = useState(0);
  const [skillsEditor, setSkillsEditor] = useState<string | null>(null);
  const [calendarTarget, setCalendarTarget] = useState<{ revision: number; capability?: CalendarCapability }>({ revision: 0 });
  const openCalendar: OpenCalendar = capability => {
    setCalendarTarget(previous => ({ revision: previous.revision + 1, capability }));
    onNavigate("integrations");
  };
  useEffect(() => {
    if (tab !== "integrations" && calendarTarget.capability) setCalendarTarget({ revision: calendarTarget.revision });
  }, [tab, calendarTarget]);
  const [selectedMember, setSelectedMember] = useState<{ id: string; name: string } | null>(null);
  const [managingAccounts, setManagingAccounts] = useState(false);
  const returnToMembers = () => {
    setSelectedMember(null);
    setSettingsOverviewRevision(value => value + 1);
    void onRefreshHouseholdEditor();
  };
  const returnToPeople = () => {
    returnToMembers();
    setManagingAccounts(false);
  };
  const manageAccounts = (accountId?: string) => {
    setSelectedMember(accountId ? { id: accountId, name: "Member account" } : null);
    setManagingAccounts(true);
  };
  useEffect(() => {
    if (tab !== "members" || !isAdmin) {
      setSelectedMember(null);
      setManagingAccounts(false);
    }
  }, [tab, isAdmin]);
  const [visitedSections, setVisitedSections] = useState<Set<SettingsTab>>(() => new Set([tab]));
  const headingRef = useRef<HTMLHeadingElement>(null);
  useEffect(() => { if (tab === "members") headingRef.current?.focus({ preventScroll: true }); }, [selectedMember, managingAccounts, tab]);
  useEffect(() => {
    setVisitedSections((value) => new Set([...value, tab]));
    headingRef.current?.focus({ preventScroll: true });
  }, [tab]);
  const [web, setWeb] = useState<WebToolsSettings | null>(null); const [webNotice, setWebNotice] = useState("");
  const [memory, setMemory] = useState<MemorySettings | null>(null); const [memoryNotice, setMemoryNotice] = useState("");
  useEffect(() => { if (!isAdmin) return; void daemonRequest<{ workspace_root: string; workspace_configured: boolean; legacy_users_root: string; mirror_automation_messages_to_preferred_channel: boolean }>("settings").then((result) => { setRoot(result.workspace_root || ""); setMirrorAutomationMessages(Boolean(result.mirror_automation_messages_to_preferred_channel)); if (!result.workspace_configured) setNotice("Workspace directory is not configured. Set it here to continue."); }).catch((cause: unknown) => setWorkspaceNotice(timezoneSettingsError(cause))); void daemonRequest<{ timezone: string }>("timezone_settings", { actor_user_id: user }).then((result) => setTimezone(result.timezone)).catch((cause: unknown) => setNotice(timezoneSettingsError(cause))); }, [user, isAdmin]);
  useEffect(() => { if (isAdmin && tab === "tools" && !web) void daemonRequest<{ user: { user_id: string } | null }>("current_user").then(async (current) => { if (!current.user) return; const result = await daemonRequest<{ settings: WebToolsSettings }>("web_tools_settings", { actor_user_id: current.user.user_id }); setWeb(result.settings); }).catch((cause: unknown) => setWebNotice(cause instanceof Error ? cause.message : "Web Tools unavailable")); }, [tab, isAdmin]);
  useEffect(() => { if (!isAdmin) return; void daemonRequest<{ user: { user_id: string } | null }>("current_user").then(async (current) => { if (!current.user) return; const result = await daemonRequest<{ settings: MemorySettings }>("memory_settings", { actor_user_id: current.user.user_id }); setMemory(result.settings); }).catch((cause: unknown) => setMemoryNotice(cause instanceof Error ? cause.message : "Memory settings unavailable")); }, [user, isAdmin]);
  const save = async () => { try { const persisted = await daemonRequest<{ workspace_root: string }>("settings"); const result = await daemonRequest<{ workspace_root: string; warning_repository_path?: boolean; mirror_automation_messages_to_preferred_channel: boolean }>("save_settings", { actor_user_id: user, workspace_root: persisted.workspace_root, mirror_automation_messages_to_preferred_channel: mirrorAutomationMessages }); setMirrorAutomationMessages(Boolean(result.mirror_automation_messages_to_preferred_channel)); onWorkspaceConfigured(); setNotice(result.warning_repository_path ? "Saved. This path is inside the repository; keep it ignored." : "Delivery settings saved."); } catch (cause) { setNotice(timezoneSettingsError(cause)); } };
  const saveWorkspace = async () => { if (!root.trim() || savingWorkspace) return; setSavingWorkspace(true); setWorkspaceNotice("Checking and migrating existing files if needed. The first save can take a few minutes while skills and managed project files are copied."); let workspaceSaved = false; try { const result = await daemonRequest<{ workspace_root: string; warning_repository_path?: boolean }>("save_settings", { actor_user_id: user, workspace_root: root }); setRoot(result.workspace_root); onWorkspaceConfigured(); workspaceSaved = true; setWorkspaceNotice("Workspace saved. Saving timezone…"); const timezoneResult = await daemonRequest<{ timezone: string }>("save_timezone_settings", { actor_user_id: user, timezone }); if (timezoneResult.timezone !== timezone.trim()) throw new Error("The daemon did not persist the requested timezone"); setTimezone(timezoneResult.timezone); onTimezoneChange(timezoneResult.timezone); setWorkspaceNotice(result.warning_repository_path ? `Workspace and timezone saved. Workspace: ${result.workspace_root}. This path is inside the repository; keep it ignored.` : `Workspace and timezone saved. Workspace: ${result.workspace_root}.`); } catch (cause) { const message = cause instanceof Error ? cause.message : "Settings could not be saved."; setWorkspaceNotice(workspaceSaved ? `Workspace saved, but timezone could not be saved: ${message}` : timezoneSettingsError(cause)); } finally { setSavingWorkspace(false); } };
  const chooseWorkspace = async () => { try { const selected = await openFileDialog({ title: "Choose Alphonse Workspace", multiple: false, directory: true }); if (typeof selected === "string") { setRoot(selected); setWorkspaceNotice(""); } } catch (cause) { setWorkspaceNotice(cause instanceof Error ? cause.message : "Folder picker could not be opened."); } };
  const saveWeb = async () => { if (!web) return; try { const current = await daemonRequest<{ user: { user_id: string } | null }>("current_user"); if (!current.user) return; const result = await daemonRequest<{ settings: WebToolsSettings }>("save_web_tools_settings", { actor_user_id: current.user.user_id, values: web }); setWeb(result.settings); setWebNotice("Saved. Newly started tasks can use enabled Web Tools."); } catch (cause) { setWebNotice(cause instanceof Error ? cause.message : "Save failed"); } };
  const chooseNotificationSound = async () => {
    const selected = await openFileDialog({
      title: "Choose notification sound",
      multiple: false,
      directory: false,
      filters: [{ name: "Audio", extensions: ["aif", "aiff", "caf", "m4a", "mp3", "wav"] }],
    });
    if (typeof selected === "string") onDesktopNotificationsChange({ ...desktopNotifications, soundFile: selected });
  };
  const verify = async (kind: "search" | "fetch") => {
    try {
      const current = await daemonRequest<{ user: { user_id: string } | null }>("current_user");
      if (!current.user) return;
      const { result } = await daemonRequest<{ result: { exception?: { message?: string }; result_count?: number; partial?: boolean } }>(
        "verify_web_tools", { actor_user_id: current.user.user_id, kind },
      );
      if (result.exception?.message) setWebNotice(result.exception.message);
      else if (kind === "fetch") setWebNotice("Public fetch verified.");
      else if (result.partial) setWebNotice("SearXNG returned partial results. Some upstream search engines failed.");
      else if ((result.result_count ?? 0) > 0) setWebNotice("SearXNG search verified.");
      else setWebNotice("SearXNG responded, but the verification query returned no results.");
    } catch (cause) {
      setWebNotice(cause instanceof Error ? cause.message : "Verification failed");
    }
  };
  const saveMemory = async () => { if (!memory) return; try { const current = await daemonRequest<{ user: { user_id: string } | null }>("current_user"); if (!current.user) return; const result = await daemonRequest<{ settings: MemorySettings }>("save_memory_settings", { actor_user_id: current.user.user_id, values: memory }); setMemory(result.settings); setMemoryNotice("Saved. New tasks use these limits."); } catch (cause) { setMemoryNotice(cause instanceof Error ? cause.message : "Memory settings could not be saved"); } };
  const allowed = canOpenSettingsSection(tab, isAdmin, canEditHousehold);
  return <section className="settings-workspace">
    {tab !== "integrations" && <header className={`settings-workspace-header${tab === "model" ? " model-settings-header" : ""}`}><div>{tab === "members" && managingAccounts ? <><nav className="settings-breadcrumb" aria-label="Breadcrumb"><span>Settings</span><ChevronRight aria-hidden="true" /><button type="button" onClick={returnToPeople}>People</button>{selectedMember && <><ChevronRight aria-hidden="true" /><button type="button" onClick={returnToMembers}>Registered accounts</button></>}</nav><h1 ref={headingRef} tabIndex={-1}>{selectedMember?.name || "Registered accounts"}</h1><p>Manage Alphonse accounts and communication channels.</p></> : <><p className="eyebrow">Settings / {(tab === "household-profile" || tab === "members") ? "Household" : tab === "member-preferences" ? "Personal" : SETTINGS_SECTIONS.find(([id]) => id === tab)?.[1]}</p><h1 ref={headingRef} tabIndex={-1}>{workspaceRequired ? "Set up Alphonse Workspace" : tab === "appearance" ? "Make yourself at home." : SETTINGS_SECTIONS.find(([id]) => id === tab)?.[1]}</h1><p>{tab === "skills" ? "Explore what you can ask in your private Desktop conversation." : tab === "appearance" ? "A familiar Alphonse, with a quieter canvas." : tab === "dreaming" ? "Alphonse can revisit conversations to spot chores he could take on. He’ll ask before taking responsibility." : tab === "model" ? "Choose the model Alphonse uses for new tasks." : tab === "household-profile" ? "Edit the shared guidance and facts Alphonse can use around the household." : tab === "members" ? "Manage people, registered accounts, and contact setup." : tab === "member-preferences" ? "Choose how Alphonse addresses and communicates with you." : "Manage Alphonse from a dedicated workspace."}</p></>}</div></header>}
    {!allowed && <p role="alert">This section requires an administrator.</p>}
    {workspaceRequired && <p className="settings-setup-notice" role="alert">{isAdmin ? "Choose and save a Workspace directory to continue." : "Ask the administrator to configure the Workspace directory."}</p>}
    {visitedSections.has("general") && <div hidden={tab !== "general"} className="general-settings">
      <section className="setting-group">
        <div className="setting-group-heading"><h3>Messaging</h3><p>Choose how messages are sent from the desktop conversation.</p></div>
        <label className="setting-row"><input type="checkbox" checked={enterToSend} onChange={(event) => onEnterToSendChange(event.target.checked)} /> Enter sends message</label>
        <fieldset className="conversation-send-setting"><legend>While Alphonse is working, default to</legend>
          <label className="setting-row"><input type="radio" name="conversation-send-default" checked={conversationSendMode === "queue"} onChange={() => onConversationSendModeChange("queue")} /> Send after the current task</label>
          <label className="setting-row"><input type="radio" name="conversation-send-default" checked={conversationSendMode === "steer"} onChange={() => onConversationSendModeChange("steer")} /> Send as an update to the current task</label>
          <small>You can choose the other action for any message. This preference is saved on this device.</small>
          <small>When Jev is configured, your unsent draft and the current request are sent to Jev after you pause typing to suggest an action. If Jev is unavailable, no suggestion appears.</small>
        </fieldset>
      </section>
      {isAdmin && <><section className="setting-group">
        <div className="setting-group-heading"><h3>Workspace &amp; time</h3><p>Set the root directory Alphonse uses for users, projects, skills, and agent configuration. This must match the Workspace directory selected by the administrator.</p></div>
        {!root && <p role="alert">No Workspace directory has been configured. Choose one to enable normal use.</p>}
        <label>Workspace directory</label><div className="workspace-picker"><input aria-label="Selected Workspace directory" readOnly value={root} placeholder="Choose a folder in Finder" /><button type="button" onClick={() => void chooseWorkspace()}>Choose folder…</button></div>
        <label>Timezone<input value={timezone} placeholder="America/Mexico_City" onChange={(event) => setTimezone(event.target.value)} /><small>Use an IANA timezone. New scheduled tasks use this unless one is explicitly specified.</small></label>
        <div className="settings-save-actions"><button type="button" disabled={!root.trim() || savingWorkspace} onClick={() => void saveWorkspace()}>{savingWorkspace ? "Migrating & saving…" : "Save Workspace & time"}</button>{workspaceNotice && <p role="status" aria-live="polite">{workspaceNotice}</p>}</div>
      </section>
      <section className="setting-group">
        <div className="setting-group-heading"><h3>Delivery</h3><p>Control whether automation messages are also delivered outside of Desktop.</p></div>
        <label className="setting-row"><input type="checkbox" checked={mirrorAutomationMessages} onChange={(event) => setMirrorAutomationMessages(event.target.checked)} /> Also send reminders and scheduled-task messages to the recipient’s preferred channel</label>
        <small>Desktop delivery remains unchanged. When enabled, Alphonse sends one additional copy to the recipient’s preferred configured channel.</small>
        <div className="settings-save-actions"><button onClick={() => void save()}>Save delivery settings</button>{notice && <p role="status">{notice}</p>}</div>
      </section>
      <section className="setting-group">
        <div className="setting-group-heading"><h3>Conversation memory</h3><p>Set how much conversation history Alphonse retains before it compacts the ledger.</p></div>
        {memory && <><label>Ledger limit (bytes)<input type="number" value={memory.max_ledger_bytes} onChange={(event) => setMemory({ ...memory, max_ledger_bytes: Number(event.target.value) })} /></label><label>Compaction limit (words)<input type="number" value={memory.compaction_summary_max_words} onChange={(event) => setMemory({ ...memory, compaction_summary_max_words: Number(event.target.value) })} /></label><div className="settings-save-actions"><button onClick={() => void saveMemory()}>Save memory settings</button>{memoryNotice && <p role="status">{memoryNotice}</p>}</div></>}
        {!memory && memoryNotice && <p role="status">{memoryNotice}</p>}
      </section>
      </>}
    </div>}
    {visitedSections.has("notifications") && <div hidden={tab !== "notifications"} className="general-settings">
      <div className="mockup-settings-rows">
        <div className="mockup-settings-row"><div><h3>Questions and approvals</h3><p>Let me know when Alphonse needs my input.</p></div><label className="mockup-switch"><input type="checkbox" aria-label="Questions and approvals" checked={desktopNotifications.questions} onChange={event => onDesktopNotificationsChange({ ...desktopNotifications, questions: event.target.checked })} /><span /></label></div>
        <div className="mockup-settings-row"><div><h3>Blocked or failed work</h3><p>Bring problems to my attention clearly.</p></div><label className="mockup-switch"><input type="checkbox" aria-label="Blocked or failed work" checked={desktopNotifications.workProblems} onChange={event => onDesktopNotificationsChange({ ...desktopNotifications, workProblems: event.target.checked })} /><span /></label></div>
      </div>
      <details className="mockup-config-details"><summary>Desktop alert settings</summary><section className="setting-group">
        <div className="setting-group-heading"><h3>Desktop alerts</h3><p>When Alphonse needs your input or completes a task, notify you while this window is in the background.</p></div>
        <label className="setting-row"><input type="checkbox" checked={desktopNotifications.enabled} onChange={(event) => onDesktopNotificationsChange({ ...desktopNotifications, enabled: event.target.checked })} /> Show native notifications</label>
        <label className="setting-row"><input type="checkbox" checked={desktopNotifications.sound} disabled={!desktopNotifications.enabled} onChange={(event) => onDesktopNotificationsChange({ ...desktopNotifications, sound: event.target.checked })} /> Play an alert sound</label>
        <div className="input-row"><label>Notification sound<input readOnly value={desktopNotifications.soundFile || "Use macOS default alert sound"} aria-label="Notification sound" /></label></div>
        <div className="settings-save-actions"><button type="button" disabled={!desktopNotifications.enabled || !desktopNotifications.sound} onClick={() => void chooseNotificationSound()}>Choose sound file</button><button type="button" disabled={!desktopNotifications.enabled || !desktopNotifications.sound || !desktopNotifications.soundFile} onClick={() => onDesktopNotificationsChange({ ...desktopNotifications, soundFile: "" })}>Use macOS default</button></div>
        <label className="setting-row"><input type="checkbox" checked={desktopNotifications.onlyWhenUnfocused} disabled={!desktopNotifications.enabled} onChange={(event) => onDesktopNotificationsChange({ ...desktopNotifications, onlyWhenUnfocused: event.target.checked })} /> Notify only when Alphonse is not focused</label>
        <div className="settings-save-actions"><button type="button" disabled={!desktopNotifications.enabled} onClick={onTestDesktopNotification}>Test alert</button></div>
      </section></details>
    </div>}
    {visitedSections.has("appearance") && <div hidden={tab !== "appearance"}><AppearanceSettingsSection value={desktopStyle} onChange={onDesktopStyleChange} mascotMotion={mascotMotion} onMascotMotionChange={onMascotMotionChange} onSkills={isAdmin ? () => onNavigate("skills") : undefined} onWidgets={onWidgets} /></div>}
    {visitedSections.has("tools") && isAdmin && <div hidden={tab !== "tools"} className="tools-settings">
      <VoicePreference owner={user} />
      <MediaToolsSettingsSection />
      {tab === "tools" && <TelegramImageSettings key={user} user={user} />}
      <TrustedLocalBashSettings />
      <OwnerContinuationSettings />
      <CodeModeSettingsSection user={user} />
      <section className="setting-group">
        <div className="setting-group-heading"><h3>Web Tools</h3><p>Run SearXNG separately in Docker with JSON output enabled. Alphonse connects to it; it does not manage Docker.</p></div>
        {web && <>
          <label className="setting-row"><input type="checkbox" checked={web.enabled} onChange={(event) => setWeb({ ...web, enabled: event.target.checked })} /> Enable Web Search and Fetch</label>
          <div className="input-row"><label>SearXNG URL<input value={web.searxng_base_url} placeholder="http://127.0.0.1:8080" onChange={(event) => setWeb({ ...web, searxng_base_url: event.target.value })} /></label></div>
          <div className="input-row"><label>Search timeout (seconds)<input type="number" value={web.search_timeout_seconds} onChange={(event) => setWeb({ ...web, search_timeout_seconds: Number(event.target.value) })} /></label></div>
          <div className="input-row"><label>Fetch timeout (seconds)<input type="number" value={web.fetch_timeout_seconds} onChange={(event) => setWeb({ ...web, fetch_timeout_seconds: Number(event.target.value) })} /></label></div>
          <div className="input-row"><label>Fetch text limit<input type="number" value={web.fetch_max_chars} onChange={(event) => setWeb({ ...web, fetch_max_chars: Number(event.target.value) })} /></label></div>
          <div className="settings-save-actions"><button onClick={() => void saveWeb()}>Save Web Tools</button><button onClick={() => void verify("search")}>Verify SearXNG</button><button onClick={() => void verify("fetch")}>Verify Fetch</button>{webNotice && <p role="status">{webNotice}</p>}</div>
        </>}
        {!web && webNotice && <p role="status">{webNotice}</p>}
      </section>
    </div>}
    {visitedSections.has("integrations") && <div hidden={tab !== "integrations"} className="mcp-workspace"><IntegrationsWorkspace key={`${user}:${integrationsOverviewRevision}:${calendarTarget.revision}`} calendarRequested={calendarTarget.capability} user={user} isAdmin={isAdmin} active={active && tab === "integrations"} outlookRequested={outlookRequested} onOutlookOpened={onOutlookOpened} gmailRequested={gmailRequested} onGmailOpened={onGmailOpened} diagnosticTarget={diagnosticTarget} onCompleteDiagnostic={onCompleteDiagnostic} onReturnDiagnostic={onReturnDiagnostic} mcpSetupRequest={mcpSetupRequest} onCancelMcpSetup={onCancelMcpSetup} onConversation={onConversation} /></div>}
    {visitedSections.has("dreaming") && isAdmin && <div hidden={tab !== "dreaming"}><DreamSettings key={user} active={active && tab === "dreaming"} /></div>}
    {visitedSections.has("automations") && isAdmin && <div hidden={tab !== "automations"}><AutomationsSettingsSection user={user} /></div>}
    {visitedSections.has("model") && isAdmin && <div hidden={tab !== "model"}><ModelSettingsSection /></div>}
    {visitedSections.has("system-one") && isAdmin && <div hidden={tab !== "system-one"}><SystemOneSettingsSection user={user} /></div>}
    {visitedSections.has("household-profile") && canEditHousehold && <div hidden={tab !== "household-profile"} className="mockup-settings-content"><HouseholdProfileSettings key={user} user={user} active={active && tab === "household-profile"} /></div>}
    {visitedSections.has("agent-config") && isAdmin && <div hidden={tab !== "agent-config"} className="mockup-settings-content"><section className="mockup-settings-card"><h3>Household guidance</h3><p>Use Household profile to edit shared guidance or review the previous documents.</p>{canEditHousehold && <button type="button" onClick={() => onNavigate("household-profile")}>Open Household profile</button>}</section><p className="mockup-warning">Detailed diagnostic information is available deliberately. Everyday conversation shows useful actions, outcomes, and blockers.</p></div>}
    {visitedSections.has("skills") && isAdmin && <div className={skillsEditor === null ? "mockup-settings-content" : "settings-skills-screen"} hidden={tab !== "skills"}>{skillsEditor === null ? <SettingsSkillsOverview user={user} active={active && tab === "skills"} onSelect={setSkillsEditor} /> : <SkillsWorkspace user={user} active={active && tab === "skills"} onCalendar={openCalendar} initialSkillId={skillsEditor} onClose={() => setSkillsEditor(null)} />}</div>}
    {visitedSections.has("members") && <div hidden={tab !== "members"} className="mockup-settings-content">
      <section hidden={managingAccounts}><HouseholdPeopleSettings key={user} user={user} isAdmin={canEditHousehold} onManageAccounts={manageAccounts} accountRevision={overviewRevision} active={active && tab === "members" && !managingAccounts} />
        {isAdmin && !canEditHousehold && <button type="button" onClick={() => manageAccounts()}>Manage accounts</button>}
      </section>
      {isAdmin && managingAccounts && (selectedMember
        ? <section className="member-details-screen" aria-label="Member details"><UsersModal key={selectedMember.id || "new"} embedded initialUserId={selectedMember.id} createOnly={!selectedMember.id} onCreated={member => setSelectedMember({ id: member.user_id, name: member.display_name })} onClose={returnToMembers} /></section>
        : <><SettingsMembersOverview key={overviewRevision} user={user} isAdmin onSelect={setSelectedMember} /><button className="member-add" type="button" onClick={() => setSelectedMember({ id: "", name: "Add account" })}><Plus size={15} /> Add account</button></>)}
    </div>}
    {visitedSections.has("member-preferences") && <div hidden={tab !== "member-preferences"} className="mockup-settings-content"><MemberPreferencesSettings key={user} user={user} /></div>}
  </section>;
}

function CodeModeSettingsSection({ user }: { user: string }) {
  const [settings, setSettings] = useState<CodeModeSettings | null>(null);
  const [notice, setNotice] = useState("");
  const [verifying, setVerifying] = useState(false);
  const load = async () => {
    const result = await daemonRequest<{ settings: CodeModeSettings }>("code_mode_settings", { actor_user_id: user });
    setSettings(result.settings);
  };
  useEffect(() => { void load().catch((cause: unknown) => setNotice(cause instanceof Error ? cause.message : "Code Mode settings unavailable")); }, [user]);
  const save = async () => {
    if (!settings) return;
    const weakened = [!settings.network_disabled && "network access", !settings.read_only_filesystem && "a writable container filesystem", !settings.run_as_non_root && "root container user", !settings.drop_all_capabilities && "Linux capabilities", !settings.no_new_privileges && "privilege escalation protection"].filter(Boolean) as string[];
    if (weakened.length && !window.confirm(`Advanced Sandbox Config weakens: ${weakened.join(", ")}. Generated programs may gain access to local resources. Save this configuration?`)) return;
    try {
      const result = await daemonRequest<{ settings: CodeModeSettings }>("save_code_mode_settings", { actor_user_id: user, values: settings, acknowledge_unsafe: weakened.length > 0 });
      setSettings(result.settings); setNotice("Saved. New program phases use this configuration.");
    } catch (cause) { setNotice(cause instanceof Error ? cause.message : "Code Mode settings could not be saved"); }
  };
  const verify = async () => {
    setVerifying(true); setNotice("Verifying Docker and the configured Python image…");
    try {
      const result = await daemonRequest<{ settings: CodeModeSettings; result: { ready: boolean; error?: string; preview?: string } }>("verify_code_mode", { actor_user_id: user });
      setSettings(result.settings); setNotice(result.result.ready ? (result.result.preview || "Docker verified.") : (result.result.error || "Docker verification failed."));
    } catch (cause) { setNotice(cause instanceof Error ? cause.message : "Docker verification failed"); } finally { setVerifying(false); }
  };
  const restoreSafeDefaults = () => {
    if (!settings || !window.confirm("Restore all Code Mode settings to their safe defaults? Save afterward to apply them.")) return;
    setSettings({ ...settings, enabled: false, docker_bin: "docker", image: "python:3.11-slim", timeout_seconds: 60, max_tool_calls: 16, max_parallel_calls: 4, memory_mb: 256, cpu_count: 0.5, pid_limit: 64, tmpfs_mb: 64, network_disabled: true, read_only_filesystem: true, run_as_non_root: true, drop_all_capabilities: true, no_new_privileges: true, weakened_protections: [] });
    setNotice("Safe defaults restored locally. Save to apply them.");
  };
  const toggle = (field: "network_disabled" | "read_only_filesystem" | "run_as_non_root" | "drop_all_capabilities" | "no_new_privileges", label: string) => settings && <label className="setting-row"><input type="checkbox" checked={settings[field]} onChange={(event) => setSettings({ ...settings, [field]: event.target.checked })} /> {label}</label>;
  if (!settings) return <section className="setting-group"><div className="setting-group-heading"><h3>Code Mode</h3><p>{notice || "Loading…"}</p></div></section>;
  return <section className="setting-group">
    <div className="setting-group-heading"><h3>Code Mode</h3><p>Run a bounded Python program that can call Alphonse’s host-side tools. Docker is required; no `.env` credentials are used.</p></div>
    <label className="setting-row"><input type="checkbox" checked={settings.enabled} onChange={(event) => setSettings({ ...settings, enabled: event.target.checked })} /> Enable Code Mode</label>
    <p role="status">Docker status: {settings.verification_ready ? "verified" : "not verified"}{settings.verification_error ? ` — ${settings.verification_error}` : ""}</p>
    <div className="input-row"><label>Docker binary<input value={settings.docker_bin} onChange={(event) => setSettings({ ...settings, docker_bin: event.target.value })} /></label></div>
    <div className="input-row"><label>Python image<input value={settings.image} onChange={(event) => setSettings({ ...settings, image: event.target.value })} /></label></div>
    <div className="input-row"><label>Program timeout (seconds)<input type="number" value={settings.timeout_seconds} onChange={(event) => setSettings({ ...settings, timeout_seconds: Number(event.target.value) })} /></label></div>
    <div className="input-row"><label>Tool-call limit<input type="number" value={settings.max_tool_calls} onChange={(event) => setSettings({ ...settings, max_tool_calls: Number(event.target.value) })} /></label></div>
    <div className="input-row"><label>Parallel-call limit<input type="number" value={settings.max_parallel_calls} onChange={(event) => setSettings({ ...settings, max_parallel_calls: Number(event.target.value) })} /></label></div>
    <section className="advanced-sandbox-config" aria-labelledby="advanced-sandbox-config-title">
      <div className="advanced-sandbox-config-heading"><h4 id="advanced-sandbox-config-title">Advanced Sandbox Config</h4><p role="alert">Warning: weakening these protections can expose the local machine, network, credentials, or family data to generated programs. Each unsafe save requires confirmation.</p></div>
      <div className="input-row"><label>Memory limit (MB)<input type="number" value={settings.memory_mb} onChange={(event) => setSettings({ ...settings, memory_mb: Number(event.target.value) })} /></label></div>
      <div className="input-row"><label>CPU limit<input type="number" step="0.1" value={settings.cpu_count} onChange={(event) => setSettings({ ...settings, cpu_count: Number(event.target.value) })} /></label></div>
      <div className="input-row"><label>PID limit<input type="number" value={settings.pid_limit} onChange={(event) => setSettings({ ...settings, pid_limit: Number(event.target.value) })} /></label></div>
      <div className="input-row"><label>Temporary filesystem (MB)<input type="number" value={settings.tmpfs_mb} onChange={(event) => setSettings({ ...settings, tmpfs_mb: Number(event.target.value) })} /></label></div>
      <div className="sandbox-protections">{toggle("network_disabled", "Disable network access")}{toggle("read_only_filesystem", "Use a read-only container filesystem")}{toggle("run_as_non_root", "Run as a non-root user")}{toggle("drop_all_capabilities", "Drop all Linux capabilities")}{toggle("no_new_privileges", "Prevent new privileges")}</div>
      <div className="sandbox-restore-actions"><button type="button" onClick={restoreSafeDefaults}>Restore safe defaults</button></div>
    </section>
    <div className="settings-save-actions"><button onClick={() => void save()}>Save Code Mode</button><button disabled={verifying} onClick={() => void verify()}>{verifying ? "Verifying Docker…" : "Verify Docker"}</button>{notice && <p role="status">{notice}</p>}</div>
  </section>;
}

export function SettingsSkillsOverview({ user, onSelect, active = true }: { user: string; active?: boolean; onSelect: (id: string) => void }) {
  const [skills, setSkills] = useState<SkillOverviewRecord[]>([]);
  const [diagnostics, setDiagnostics] = useState<Array<{ directory: string; error: string; category: string }>>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  useEffect(() => { let current = true; void daemonRequest<{ skills: SkillOverviewRecord[]; diagnostics?: typeof diagnostics }>("skills_overview", { actor_user_id: user }).then(result => { if (current) { setSkills(result.skills); setDiagnostics(result.diagnostics || []); } }).catch((cause: unknown) => { if (current) setError(cause instanceof Error ? cause.message : "Skills could not be loaded."); }).finally(() => { if (current) setLoading(false); }); return () => { current = false; }; }, [user]);
  return <><div className="skills-overview-heading"><div><h2>Available skills</h2><p>Choose a skill for examples, setup and appearance.</p></div><button type="button" onClick={() => onSelect("")}>Manage packages</button></div><SkillOverviewCards user={user} active={active} skills={skills} onSelect={onSelect} />{loading && <p role="status">Loading skills…</p>}{!loading && !error && !skills.length && <p>No skills installed yet. Manage packages to install or create one.</p>}{error && <p role="alert">Skills could not be loaded: {error}</p>}{diagnostics.map(item => <p role="status" key={item.directory}>Package unavailable ({item.category}): {item.directory} · {item.error}</p>)}</>;
}

export function SkillOverviewCards({ user, skills, onSelect, active = true }: { user: string; skills: SkillOverviewRecord[]; onSelect: (id: string) => void; active?: boolean }) {
  const calendar = useCalendarAccess(user, active && skills.some(skill => skill.bundled && skill.id === "skill:family-calendar"));
  return <div className="mockup-skills-grid">
    <article className="mockup-settings-card mockup-skill-feature"><div className="mockup-skill-heading">
      <MascotImage state="idle" /><div><h3>Everyday assistant</h3><p>Ask Alphonse a question or request a draft. No project needed.</p></div>
    </div></article>
    {skills.map(skill => {
      const guide = starterGuide(skill);
      const isCalendar = guide && skill.id === "skill:family-calendar";
      const readiness = isCalendar ? calendar?.summary ?? "Checking settings…" : guide?.available ?? "Installed skill";
      return <button type="button" className="mockup-settings-card mockup-skill-card" key={skill.id} onClick={() => onSelect(skill.id)}>
        <div className="mockup-skill-heading">
          <SkillAppearancePreview user={user} appearance={skill.appearance || null} />
          <div><h3>{guide?.title ?? skill.title}</h3><span>{readiness}</span></div>
        </div>
        <p>{guide ? `“${guide.example}”` : skill.description}</p>
        <span className="mockup-skill-action">{isCalendar ? "Usage & Calendar setup" : guide ? "See how to ask" : "Manage skill"} →</span>
      </button>;
    })}
  </div>;
}

function SettingsMembersOverview({ user, isAdmin, onSelect }: { user: string; isAdmin: boolean; onSelect: (member: { id: string; name: string }) => void }) {
  const [members, setMembers] = useState<ManagedUser[]>([]); const [error, setError] = useState("");
  useEffect(() => { let current = true; setMembers([]); setError(""); const load = isAdmin ? daemonRequest<{ users: ManagedUser[] }>("users").then(result => result.users) : daemonRequest<{ members: ManagedUser[] }>("household_overview", { actor_user_id: user }).then(result => result.members); void load.then(result => { if (current) setMembers(result); }).catch(() => { if (current) setError("Household members could not be loaded."); }); return () => { current = false; }; }, [user, isAdmin]);
  return <>{members.map(member => <button type="button" className="mockup-settings-card mockup-member-card" key={member.user_id} disabled={!isAdmin} onClick={() => onSelect({ id: member.user_id, name: member.display_name })}><span className="member-initials">{member.display_name.slice(0, 1).toLocaleUpperCase()}</span><span className="mockup-member-info"><strong>{member.display_name}</strong><small>{member.is_active ? member.role === "admin" ? "Administrator" : member.role : "Inactive"}</small></span>{member.user_id === user && <span className="mockup-member-current">Current member</span>}</button>)}{!isAdmin && <p>Ask an administrator to view or edit member details.</p>}{error && <p role="alert">{error}</p>}</>;
}

export function WidgetCatalogDialog({ state, act, member, onClose }: { state: DrawerState; act: (action: DrawerAction) => void; member: string; onClose: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => { dialog.current?.showModal(); return () => { dialog.current?.close(); }; }, []);
  return <dialog ref={dialog} className="settings-catalog-dialog" aria-labelledby="widget-catalog-heading" onCancel={event => { event.preventDefault(); onClose(); }}><header><div><h2 id="widget-catalog-heading">A little help, at hand.</h2><p>Add a widget to the drawer. Lock the ones you want to keep.</p></div><button aria-label="Close widget catalog" onClick={onClose}><X size={19} /></button></header><div className="settings-catalog-grid">{WIDGET_CATALOG.map(entry => { const added = state.widgets.some(widget => widget.id === entry.kind); return <article key={entry.kind}><CalendarClock size={16} /><h3>{entry.title}</h3><p>{entry.description}</p><button disabled={!member || added} onClick={() => act({ type: "add", kind: entry.kind })}>{added ? "Added" : "Add widget"}</button></article>; })}</div></dialog>;
}

function AppearanceSettingsSection({ value, onChange, mascotMotion, onMascotMotionChange, onSkills, onWidgets }: { value: DesktopStyle; onChange: (value: DesktopStyle) => void; mascotMotion: boolean; onMascotMotionChange: (enabled: boolean) => void; onSkills?: () => void; onWidgets: () => void }) {
  return <section className="settings-panel appearance-settings mockup-settings-rows">
    <div className="mockup-settings-row"><div><h3>Color appearance</h3><p>Follow your system, or choose a skin.</p></div><select aria-label="Color appearance" value={value} onChange={(event) => onChange(event.target.value as DesktopStyle)}><option value="system">System</option><option value="light">Light</option><option value="dark">Dark</option></select></div>
    <div className="mockup-settings-row"><div><h3>Typography</h3><p>Manrope for headings · DM Sans for reading and controls.</p></div><span className="mockup-type-preview" aria-hidden="true">Aa <span>Aa</span></span></div>
    <div className="mockup-settings-row"><div><h3>Alphonse’s animations</h3><p>Keep the mascot’s expressive working states.</p></div><label className="mockup-switch"><input type="checkbox" aria-label="Alphonse’s animations" checked={mascotMotion} onChange={event => onMascotMotionChange(event.target.checked)} /><span /></label></div>
    {onSkills && <div className="mockup-settings-row"><div><h3>Skill appearances</h3><p>Manage appearances for Alphonse’s skills.</p></div><button onClick={onSkills}>Explore skills →</button></div>}
    <div className="mockup-settings-row"><div><h3>Widget drawer</h3><p>Keep useful widgets at hand.</p></div><button onClick={onWidgets}>Explore widgets</button></div>
    <p className="mockup-settings-note">Motion follows your system’s reduced-motion preference. Fonts are available offline.</p>
  </section>;
}

type ManagedAddress = { address_id: string; integration_id: string; provider_key: string; provider_user_id: string; channel_target: string; is_preferred: boolean };
type ManagedUser = { user_id: string; display_name: string; role: string; is_active: boolean; addresses?: ManagedAddress[] };
type ProjectConfig = { scope: string; goals: string[]; duration: { ongoing: boolean; start_date: string | null; end_date: string | null }; directory_structure: string[] };
type ScheduledTask = {
  scheduled_task_id: string; job_kind?: string; owner_user_id: string; name: string; description: string; prompt: string;
  schedule: Record<string, unknown>; timezone: string; status: string; next_run_at: string | null; last_run_at: string | null;
  latest_execution?: { status: string; started_at: string; finished_at: string | null; error: string; last_error?: string } | null;
  reminder_delivery_status?: string | null;
};
type ScheduledExecution = { run_id: string; status: string; started_at: string; finished_at: string | null; error: string; last_error?: string; attempt_count: number };

function scheduleLabel(schedule: Record<string, unknown>): string {
  return schedule.kind === "once" ? `Once at ${String(schedule.run_at || "unknown")}` : `Repeats: ${String(schedule.rrule || "unknown")}`;
}

function dateLabel(value: string | null | undefined, timezone?: string): string {
  if (!value) return "—";
  try {
    return new Date(value).toLocaleString(undefined, timezone ? { timeZone: timezone } : undefined);
  } catch {
    return new Date(value).toLocaleString();
  }
}

function calendarDateLabel(value: string | null | undefined, timezone: string): { month: string; day: string; pending: boolean } {
  if (!value) return { month: "CAL", day: "—", pending: true };
  try {
    const date = new Date(value);
    if (Number.isNaN(date.getTime())) throw new Error("invalid date");
    return {
      month: new Intl.DateTimeFormat(undefined, { month: "short", timeZone: timezone || "UTC" }).format(date).toUpperCase(),
      day: new Intl.DateTimeFormat(undefined, { day: "numeric", timeZone: timezone || "UTC" }).format(date),
      pending: false,
    };
  } catch {
    return { month: "CAL", day: "—", pending: true };
  }
}

function timezoneSettingsError(cause: unknown): string {
  const message = cause instanceof Error ? cause.message : "Timezone settings unavailable";
  return message.includes("unknown_method") ? "Restart the Alphonse daemon once to enable timezone settings." : message;
}

function taskProgressIds(events: Array<{ event: { type: string; name?: string; value?: unknown } }>): string[] {
  const ids = new Set<string>();
  for (const item of events) {
    const value = item.event.name === "a2ui.envelope" && typeof item.event.value === "object" && item.event.value !== null ? item.event.value as { createSurface?: { surfaceId?: unknown } } : null;
    const surfaceId = value?.createSurface?.surfaceId;
    if (typeof surfaceId === "string" && surfaceId.startsWith("task-progress:")) ids.add(surfaceId.slice("task-progress:".length));
  }
  return [...ids];
}

function questionTaskId(surface: A2uiSurface): string {
  const question = surface.dataModel.question;
  return typeof question === "object" && question !== null && "task_id" in question ? String((question as { task_id?: unknown }).task_id || "") : "";
}

function ScheduleManager({ embedded = false, actorUserId, initialTaskId = "", onClose, onChanged, review, ownerOnly, checksAvailable, recoveryItems }: {
  review: (item: Commitment) => void; ownerOnly: boolean; checksAvailable: boolean; recoveryItems?: Commitment[];
  onChanged: () => void; embedded?: boolean; actorUserId: string; initialTaskId?: string; onClose: () => void }) {
  const [users, setUsers] = useState<ManagedUser[]>([]); const [ownerId, setOwnerId] = useState(actorUserId); const [status, setStatus] = useState("");
  const [tasks, setTasks] = useState<ScheduledTask[]>([]); const [selected, setSelected] = useState<ScheduledTask | null>(null); const [executions, setExecutions] = useState<ScheduledExecution[]>([]);
  const [name, setName] = useState(""); const [prompt, setPrompt] = useState(""); const [notice, setNotice] = useState(""); const [removeOpen, setRemoveOpen] = useState(false);
  const requests = useRef({ list: 0, history: 0 });
  const initialSelection = useRef("");
  const [loading, setLoading] = useState(true);
  const [historyLoading, setHistoryLoading] = useState(false);
  const [mutating, setMutating] = useState(false);
  const mutationPending = useRef(false);
  useEffect(() => () => { requests.current.list++; requests.current.history++; }, []);
  const isAdmin = users.some((item) => item.user_id === actorUserId && item.role === "admin");
  const load = useCallback(async (quiet = false): Promise<boolean> => {
    const request = ++requests.current.list;
    if (!quiet) { requests.current.history++; setLoading(true); setTasks([]); setExecutions([]); }
    try {
      const [taskResult, userResult] = await Promise.all([
        daemonRequest<{ tasks: ScheduledTask[] }>("scheduled_tasks", { actor_user_id: actorUserId, owner_user_id: ownerId, status, limit: 1000 }),
        daemonRequest<{ users: ManagedUser[] }>("users"),
      ]);
      if (request !== requests.current.list) return false;
      setTasks(taskResult.tasks.filter(task => task.job_kind !== "project_check")); setUsers(userResult.users);
      setSelected((current) => current ? taskResult.tasks.find((task) => task.scheduled_task_id === current.scheduled_task_id) || (quiet ? current : null) : null);
      return true;
    } catch (cause) { if (request === requests.current.list && !quiet) { setTasks([]); setSelected(null); setExecutions([]); setNotice(cause instanceof Error ? cause.message : "Scheduled tasks could not be loaded."); } return false; }
    finally { if (request === requests.current.list && !quiet) setLoading(false); }
  }, [actorUserId, ownerId, status]);
  useEffect(() => { void load(); }, [load]);
  const select = async (task: ScheduledTask) => {
    const request = ++requests.current.history;
    setHistoryLoading(true);
    setSelected(task); setExecutions([]); setName(task.name); setPrompt(task.prompt); setRemoveOpen(false);
    try { const result = await daemonRequest<{ executions: ScheduledExecution[] }>("scheduled_executions", { actor_user_id: actorUserId, scheduled_task_id: task.scheduled_task_id, limit: 8 }); if (request === requests.current.history) setExecutions(result.executions); } catch (cause) { if (request === requests.current.history) setNotice(cause instanceof Error ? cause.message : "Execution history could not be loaded."); }
    finally { if (request === requests.current.history) setHistoryLoading(false); }
  };
  useEffect(() => {
    const target = initialTaskId !== initialSelection.current ? initialTaskId : selected?.scheduled_task_id || initialTaskId;
    const task = tasks.find((item) => item.scheduled_task_id === target);
    if (task) { initialSelection.current = initialTaskId; void select(task); }
  }, [initialTaskId, tasks]);
  const mutate = async (method: string, extra: Record<string, unknown> = {}) => {
    if (!selected || mutationPending.current) return;
    const taskId = selected.scheduled_task_id;
    mutationPending.current = true; setMutating(true); setNotice("");
    try {
      const result = await daemonRequest<{ task?: ScheduledTask; deleted?: boolean }>(method, { actor_user_id: actorUserId, scheduled_task_id: taskId, ...extra });
      const confirmed = confirmedScheduleMutation(method, taskId, result);
      setRemoveOpen(false);
      if (confirmed) {
        setSelected(confirmed);
        setTasks(current => current.map(task => task.scheduled_task_id === taskId ? confirmed : task));
      } else {
        setSelected(null); setExecutions([]); setTasks(current => current.filter(task => task.scheduled_task_id !== taskId));
      }
      onChanged();
      const refreshed = await load(true);
      const message = method === "cancel_schedule" ? "Schedule cancelled. Its execution history is preserved." : method === "delete_scheduled_task" ? "Schedule permanently deleted." : "Schedule updated.";
      setNotice(refreshed ? message : `${message} The schedule list could not be refreshed.`);
    } catch (cause) {
      const message = cause instanceof Error ? cause.message : "Scheduled task could not be updated.";
      const refreshed = await load(true);
      if (refreshed) onChanged();
      setNotice(`${message} ${refreshed ? "The schedule list was refreshed; check its current status." : "The current status could not be refreshed."}`);
    } finally { mutationPending.current = false; setMutating(false); }
  };
  const recoveryFor = (task: ScheduledTask) => ownerId === actorUserId && task.owner_user_id === actorUserId
    ? recoveryItems?.find(item => item.schedule_id === task.scheduled_task_id) : undefined;
  const recovery = selected && recoveryFor(selected);
  const readOnly = !!recovery || (ownerOnly && (!recoveryItems || ownerId !== actorUserId));
  const editable = !readOnly && (selected?.status === "active" || selected?.status === "paused");
  return <ModalFrame embedded={embedded} title="Manage schedules" onClose={onClose}>
    {checksAvailable && <CheckAgenda identity={actorUserId} />}
    {isAdmin && <div className="form-field"><label htmlFor="scheduled-owner">User</label><select id="scheduled-owner" disabled={mutating} value={ownerId} onChange={(event) => { setOwnerId(event.target.value); setSelected(null); setExecutions([]); }}>{users.map((item) => <option key={item.user_id} value={item.user_id}>{item.display_name}</option>)}</select></div>}
    <div className="form-field"><label htmlFor="scheduled-status">Status</label><select id="scheduled-status" disabled={mutating} value={status} onChange={(event) => { setStatus(event.target.value); setSelected(null); setExecutions([]); }}><option value="">All statuses</option>{["active", "paused", "completed", "cancelled", "failed"].map((value) => <option key={value} value={value}>{value}</option>)}</select></div>
    <div className="stack scheduled-task-list">{loading ? <p role="status">Loading schedules…</p> : tasks.length ? tasks.map((task) => {
      const blocked = recoveryFor(task);
      const calendar = calendarDateLabel(blocked ? null : task.next_run_at, task.timezone);
      const noNextRun = blocked?.state === "legacy" || task.status === "cancelled" || task.status === "completed" || task.status === "failed" || task.status === "paused";
      const next = calendar.pending ? (noNextRun ? "No next run" : blocked ? "Next run unconfirmed" : "Schedule pending") : "";
      return <button className={`scheduled-task-row${task.scheduled_task_id === selected?.scheduled_task_id ? " selected" : ""}`} key={task.scheduled_task_id} disabled={mutating} onClick={() => void select(task)}>
        <span className="scheduled-task-row-calendar" aria-label={next || `Next run on ${calendar.month} ${calendar.day}`}><span>{calendar.month}</span><strong>{calendar.day}</strong></span>
        <span className="scheduled-task-row-summary"><span className="scheduled-task-row-title"><strong>{task.name}</strong><small className="scheduled-task-row-status">{blocked ? scheduleReviewStatus(blocked) : task.status}</small></span><small>{next || `Next: ${dateLabel(task.next_run_at, task.timezone)}`}</small><small>{scheduleLabel(task.schedule)} · {task.timezone}</small><small>Owner: {users.find((item) => item.user_id === task.owner_user_id)?.display_name || task.owner_user_id} · Latest: {task.reminder_delivery_status ? statusName(task.reminder_delivery_status) : task.latest_execution?.status || "not run"}</small></span>
      </button>;
    }) : <p>No scheduled tasks match this filter.</p>}</div>
    {tasks.length >= 1000 && <p role="status">Showing up to 1,000 schedules. Filter by status to narrow the list.</p>}
    {selected && !loading && <section className="scheduled-task-detail">
      <div className="form-field"><label htmlFor="scheduled-name">Task name</label><input id="scheduled-name" value={name} disabled={!editable || mutating} onChange={(event) => setName(event.target.value)} /></div>
      <div className="form-field"><label htmlFor="scheduled-prompt">Stored prompt</label><textarea id="scheduled-prompt" value={prompt} disabled={!editable || mutating} onChange={(event) => setPrompt(event.target.value)} rows={6} /></div>
      <div className="form-field task-readonly"><label>Owner</label><output>{users.find((item) => item.user_id === selected.owner_user_id)?.display_name || selected.owner_user_id}</output><small>{selected.owner_user_id}</small></div>
      <div className="form-field task-readonly"><label>Status</label><output>{recovery ? scheduleReviewStatus(recovery) : selected.status}</output></div>
      <div className="form-field task-readonly"><label>Schedule</label><output>{scheduleLabel(selected.schedule)} ({selected.timezone})</output><small>Next run: {recovery ? recovery.state === "legacy" ? "None" : "Unconfirmed" : dateLabel(selected.next_run_at)} · Last run: {dateLabel(selected.last_run_at)}</small></div>
      {recovery && <button className="wd-button" onClick={() => review(recovery)}>Review this schedule</button>}
      {readOnly && !recovery && <p>Changes require a current review by the schedule owner.</p>}
      {!readOnly && <>
      {editable && <button disabled={mutating} onClick={() => void mutate("update_scheduled_task", { name, prompt })}>Save name and prompt</button>}
      <div className="dialog-actions">{selected.status === "active" && <button disabled={mutating} onClick={() => void mutate("pause_schedule")}>Suspend</button>}{!ownerOnly && selected.status === "paused" && <button disabled={mutating} onClick={() => void mutate("resume_schedule")}>Resume</button>}<button disabled={mutating} onClick={() => setRemoveOpen((value) => !value)}>Remove…</button></div>
      {removeOpen && <div className="form-field destructive-action"><p>Cancel keeps this task and its execution history. Permanent deletion removes both.</p><div className="dialog-actions">{["active", "paused"].includes(selected.status) && <button disabled={mutating} onClick={() => void mutate("cancel_schedule")}>Cancel task</button>}<button disabled={mutating} onClick={() => void mutate("delete_scheduled_task")}>Delete permanently</button></div></div>}
      </>}
      <h3>{selected.reminder_delivery_status ? "Reminder delivery" : "Recent executions"}</h3>
      <div className="execution-list">{selected.reminder_delivery_status ? <p><strong>{statusName(selected.reminder_delivery_status)}</strong></p>
        : historyLoading ? <p role="status">Loading execution history…</p>
        : executions.length ? executions.map((execution) => <p key={execution.run_id}><strong>{execution.status}</strong> · {dateLabel(execution.started_at)}{execution.error || execution.last_error ? ` · ${execution.error || execution.last_error}` : ""}</p>)
        : <p>No executions yet.</p>}</div>
    </section>}
    {mutating && <p role="status">Updating schedule…</p>}
    {notice && <p role="status">{notice}</p>}{!readOnly && <p>Create schedules by asking Alphonse in Conversation.</p>}
  </ModalFrame>;
}

function UsersModal({ embedded = false, initialUserId = "", createOnly = false, onCreated, onClose }: { embedded?: boolean; initialUserId?: string; createOnly?: boolean; onCreated?: (member: ManagedUser) => void; onClose: () => void }) {
  const [users, setUsers] = useState<ManagedUser[]>([]); const [selectedId, setSelectedId] = useState("");
  const initialSelectionApplied = useRef(false);
  const [accountsLoaded, setAccountsLoaded] = useState(false);
  const [accountsError, setAccountsError] = useState("");
  const [communicationError, setCommunicationError] = useState("");
  const [name, setName] = useState(""); const [role, setRole] = useState("member"); const [active, setActive] = useState(true); const [notice, setNotice] = useState(""); const [addresses, setAddresses] = useState<ManagedAddress[]>([]); const [communicationOptions, setCommunicationOptions] = useState<Array<{ integration_id: string; provider_key: string; label: string }>>([]); const [showCommunicationForm, setShowCommunicationForm] = useState(false); const [integrationId, setIntegrationId] = useState(""); const [providerUserId, setProviderUserId] = useState(""); const [channelTarget, setChannelTarget] = useState(""); const [confirmation, setConfirmation] = useState("");
  const load = useCallback(async () => { const result = await daemonRequest<{ users: ManagedUser[] }>("users"); setUsers(result.users); return result.users; }, []);
  const loadAccounts = useCallback(async () => {
    setAccountsError("");
    try { await load(); setAccountsLoaded(true); }
    catch (cause) { setAccountsError(errorNotice(cause, "Member accounts could not be loaded.")); }
  }, [load]);
  const loadCommunication = useCallback(async () => {
    setCommunicationError("");
    try {
      const result = await daemonRequest<{ integrations: Array<{ provider_key: string; display_name: string; integration: Record<string, unknown> | null }> }>("integrations");
      setCommunicationOptions(result.integrations.flatMap(({ integration, provider_key, display_name }) =>
        typeof integration?.integration_id === "string"
          ? [{ integration_id: integration.integration_id, provider_key, label: String(integration.display_name || display_name) }]
          : []));
    } catch (cause) {
      setCommunicationError(errorNotice(cause, "Communication options could not be loaded."));
    }
  }, []);
  useEffect(() => { void loadAccounts(); void loadCommunication(); }, [loadAccounts, loadCommunication]);
  const select = (item: ManagedUser) => {
    setSelectedId(item.user_id);
    setName(item.display_name);
    setRole(item.role);
    setActive(item.is_active);
    setAddresses(item.addresses || []);
    setNotice("");
    setConfirmation("");
  };
  useEffect(() => { if (initialSelectionApplied.current || !initialUserId) return; const member = users.find(item => item.user_id === initialUserId); if (member) { initialSelectionApplied.current = true; select(member); } }, [initialUserId, users]);
  const create = async () => { const result = await daemonRequest<{ user: ManagedUser }>("create_user", { display_name: name, role }); await load(); select(result.user); setNotice("Account created."); onCreated?.(result.user); };
  const save = async () => { if (!selectedId) return create(); await daemonRequest("update_user", { user_id: selectedId, display_name: name, role, is_active: active }); await load(); setNotice("User saved."); };
  const deactivate = async () => { if (!selectedId) return; await daemonRequest("update_user", { user_id: selectedId, is_active: !active }); setActive(!active); await load(); setNotice(active ? "User deactivated. Existing data is preserved." : "User reactivated."); };
  const selectCommunication = (nextIntegrationId: string) => { setIntegrationId(nextIntegrationId); const existing = addresses.find((address) => address.integration_id === nextIntegrationId); setProviderUserId(existing?.provider_user_id || ""); setChannelTarget(existing?.channel_target || ""); };
  const bind = async () => {
    const option = communicationOptions.find((item) => item.integration_id === integrationId);
    if (!selectedId || !option || !providerUserId) return;
    const { address } = await daemonRequest<{ address: ManagedAddress }>("bind_user_address", {
      user_id: selectedId, integration_id: option.integration_id, provider_key: option.provider_key,
      provider_user_id: providerUserId, channel_target: channelTarget || providerUserId, is_preferred: true,
    });
    setShowCommunicationForm(false);
    setAddresses((current) => [address, ...current.filter((item) => item.integration_id !== address.integration_id)
      .map((item) => ({ ...item, is_preferred: false }))]);
    setNotice("Preferred communication address saved.");
  };
  const makePreferred = async (address: ManagedAddress) => {
    const result = await daemonRequest<{ address: ManagedAddress }>("bind_user_address", {
      user_id: selectedId, integration_id: address.integration_id, provider_key: address.provider_key,
      provider_user_id: address.provider_user_id, channel_target: address.channel_target, is_preferred: true,
    });
    setAddresses((current) => current.map((item) => item.address_id === address.address_id
      ? result.address : { ...item, is_preferred: false }));
  };
  const removeAddress = async (addressId: string) => { await daemonRequest("remove_user_address", { address_id: addressId }); await load(); setAddresses((current) => current.filter((item) => item.address_id !== addressId)); };
  const remove = async () => { if (!selectedId) return; try { const result = await daemonRequest<{ deleted: number }>("delete_user", { user_id: selectedId, confirmation }); if (result.deleted) { beginCreate(); await load(); setNotice("User and all owned data permanently deleted."); } } catch (cause) { setNotice(cause instanceof Error ? cause.message : "User could not be deleted."); } };
  const beginCreate = () => { setSelectedId(""); setName(""); setRole("member"); setActive(true); setAddresses([]); setShowCommunicationForm(false); setNotice(""); setConfirmation(""); };
  if (accountsError && initialUserId && !selectedId) return <div role="alert"><p>{accountsError}</p><button type="button" onClick={() => void loadAccounts()}>Retry member details</button></div>;
  if (initialUserId && !selectedId) return <p role="status">{notice || (accountsLoaded && !users.some(member => member.user_id === initialUserId) ? "This member account is unavailable." : "Loading member details…")}</p>;
  return <ModalFrame embedded={embedded} title={embedded ? "Household" : "Users"} onClose={onClose}>
    {!initialUserId && !createOnly && <div className="stack">{users.map((item) => <button className={item.user_id === selectedId ? "selected user-card" : "user-card"} key={item.user_id} onClick={() => void select(item)}><span className="user-card-icon" aria-hidden="true">👤</span><span>{item.display_name}<small>{item.is_active ? item.role : "inactive"}</small></span></button>)}<button onClick={beginCreate}>New user</button></div>}
    <div className="form-field"><label htmlFor="user-name">Name</label><input id="user-name" value={name} onChange={(event) => setName(event.target.value)} placeholder="Name" /></div>
    <div className="form-field"><label htmlFor="user-role">Role</label><select id="user-role" value={role} onChange={(event) => setRole(event.target.value)}>{role === "owner" && <option value="owner">Owner</option>}<option value="member">Member</option><option value="caregiver">Caregiver</option><option value="admin">Admin</option></select></div>
    {selectedId && <><div className="form-field"><label>Canonical user ID</label><output>{selectedId}</output></div><h3>Preferred communication channel</h3>{communicationError && <div role="alert"><p>{communicationError}</p><button type="button" onClick={() => void loadCommunication()}>Retry communication options</button></div>}{!addresses.length && <p>No communication channel is configured.</p>}{addresses.map((address) => <div className="form-field" key={address.address_id}><label>{address.provider_key}: {address.provider_user_id}{address.is_preferred ? " (preferred)" : ""}</label><small>Delivery address: {address.channel_target || address.provider_user_id}</small><div className="dialog-actions">{!address.is_preferred && <button onClick={() => void makePreferred(address)}>Set preferred</button>}<button onClick={() => void removeAddress(address.address_id)}>Remove address</button></div></div>)}<button onClick={() => { setShowCommunicationForm(true); selectCommunication(communicationOptions[0]?.integration_id || ""); }}>Add communication</button>{showCommunicationForm && <div className="form-field"><label htmlFor="address-integration">Integration</label><select id="address-integration" value={integrationId} onChange={(event) => selectCommunication(event.target.value)}>{communicationOptions.map((option) => <option key={option.integration_id} value={option.integration_id}>{option.label}</option>)}</select><label htmlFor="address-user-id">Provider user ID</label><input id="address-user-id" value={providerUserId} onChange={(event) => setProviderUserId(event.target.value)} /><label htmlFor="address-target">Channel target</label><input id="address-target" value={channelTarget} onChange={(event) => setChannelTarget(event.target.value)} placeholder="Optional; provider user ID by default" /><button onClick={() => void bind()}>Save and set preferred</button></div>}</>}
    <div className="dialog-actions"><button disabled={!name.trim()} onClick={() => void save().catch(cause => setNotice(errorNotice(cause, "Account could not be saved.")))}>{selectedId ? "Save account" : "Create account"}</button>{selectedId && <button onClick={() => void deactivate()}>{active ? "Deactivate user" : "Reactivate user"}</button>}</div>
    {selectedId && <><h3>Permanent deletion</h3><div className="form-field"><p>This permanently deletes the user, profile, managed projects, schedules, pending questions, and channel mappings.</p><label htmlFor="delete-confirmation">Type this canonical user ID to confirm deletion</label><input id="delete-confirmation" value={confirmation} onChange={(event) => setConfirmation(event.target.value)} placeholder={selectedId} /><button disabled={confirmation !== selectedId} onClick={() => void remove()}>Delete permanently</button></div></>}
    <p>{notice}</p>
  </ModalFrame>;
}

function ProjectsWorkspace({ active, checksAvailable, user, initialTaskId = "", initialProjectId = "", selectionRequest = 0, onClose, onAgenda, onConversation, onDelegate, onQuestions }: { active: boolean; checksAvailable: boolean; user: string; initialTaskId?: string; initialProjectId?: string; selectionRequest?: number; onClose: () => void; onAgenda: (id: string) => void; onConversation: (day: string) => void; onDelegate: (project: Project) => void; onQuestions: () => void }) {
  const [projects, setProjects] = useState<ManagedProject[]>([]); const [users, setUsers] = useState<ManagedUser[]>([]); const [ownerId, setOwnerId] = useState(user); const [filter, setFilter] = useState("active"); const [showCreate, setShowCreate] = useState(false);
  const [selectedProject, setSelectedProject] = useState<ManagedProject | null>(null);
  const [overviewRevision, setOverviewRevision] = useState(0);
  const [editingProject, setEditingProject] = useState(false);
  const [projectsLoading, setProjectsLoading] = useState(true);
  const [projectsError, setProjectsError] = useState("");
  const [name, setName] = useState(""); const [description, setDescription] = useState(""); const [visibility, setVisibility] = useState<"private" | "shared">("private"); const [rootPath, setRootPath] = useState(""); const [mode, setMode] = useState<"create" | "import">("create"); const [notice, setNotice] = useState(""); const [newMemberIds, setNewMemberIds] = useState<string[]>([]);
  const load = useCallback(async () => { setProjectsLoading(true); setProjectsError(""); try { const [projectResult, userResult] = await Promise.all([daemonRequest<{ projects: ManagedProject[] }>("manageable_projects", { user }), daemonRequest<{ users: ManagedUser[] }>("users")]); setProjects(projectResult.projects); setUsers(userResult.users); setOwnerId((current) => userResult.users.some((item) => item.user_id === current) ? current : userResult.users.find((item) => item.user_id === user)?.user_id || userResult.users.find((item) => item.role === "admin")?.user_id || ""); } catch (cause) { setProjectsError(cause instanceof Error ? cause.message : "Projects could not be loaded."); } finally { setProjectsLoading(false); } }, [user]);
  useEffect(() => { void load(); }, [load]);
  const refreshProjects = async (selectedId?: string) => { await load(); if (selectedId) { const latest = await daemonRequest<{ projects: ManagedProject[] }>("manageable_projects", { user }); setSelectedProject(latest.projects.find((item) => item.project_id === selectedId) || null); } };
  const createOrImport = async (event: FormEvent) => { event.preventDefault(); try { const method = mode === "import" ? "import_project" : "create_project"; const result = await daemonRequest<{ project: ManagedProject }>(method, { user, name, description, root_path: rootPath, visibility }); if (visibility === "shared" && newMemberIds.length) await daemonRequest("update_project", { user, project_id: result.project.project_id, name, description, visibility, member_user_ids: newMemberIds }); setNotice(mode === "import" ? "Project imported." : "Project created."); setShowCreate(false); await refreshProjects(result.project.project_id); } catch (cause) { setNotice(cause instanceof Error ? cause.message : "Project could not be created."); } };
  const appliedProjectId = useRef("");
  useEffect(() => { if (initialTaskId) { setSelectedProject(null); setEditingProject(false); setShowCreate(false); setOwnerId(user); } }, [initialTaskId, selectionRequest, user]);
  useEffect(() => {
    if (initialProjectId) setFilter("");
  }, [initialProjectId, selectionRequest]);
  useEffect(() => {
    const requestKey = `${initialProjectId}:${selectionRequest}`;
    if (!initialProjectId || appliedProjectId.current === requestKey) return;
    const project = projects.find((item) => item.project_id === initialProjectId);
    if (project) { appliedProjectId.current = requestKey; setSelectedProject(project); setEditingProject(false); setShowCreate(false); setOwnerId(project.owner_user_id); }
  }, [initialProjectId, selectionRequest, projects]);
  const ownerProjects = projects.filter((item) => item.visibility === "shared" || item.owner_user_id === ownerId);
  const visibleProjects = ownerProjects.filter((item) => !item.is_system_home && (!filter || item.status === filter));
  return <div className={`projects-workspace${!editingProject && !showCreate ? " work-overview-mode" : ""}`}>
    <aside className="projects-workspace-sidebar">
      <header className="projects-workspace-heading"><button className="back-button" onClick={onClose}>← Back to Work</button><h2>Projects &amp; Tasks</h2><button onClick={() => { setOwnerId(user); setShowCreate((value) => !value); setSelectedProject(null); setEditingProject(false); }}>{showCreate ? "Cancel" : "+ New project"}</button></header>
      <div className="projects-workspace-filters"><button onClick={() => { setSelectedProject(null); setEditingProject(false); setShowCreate(false); }}>Work overview</button><label htmlFor="project-status-filter">Project list</label><select id="project-status-filter" value={filter} onChange={(event) => setFilter(event.target.value)}><option value="">All projects</option><option value="active">Active</option><option value="paused">Paused</option><option value="completed">Completed</option><option value="archived">Archived</option></select><label htmlFor="project-owner-filter">Owner</label><select id="project-owner-filter" value={ownerId} onChange={(event) => { setOwnerId(event.target.value); setSelectedProject(null); setEditingProject(false); setShowCreate(false); }}>{users.map((item) => <option key={item.user_id} value={item.user_id}>{item.display_name}</option>)}</select></div>
      {showCreate && <form className="project-create" onSubmit={createOrImport}><h3>{mode === "import" ? "Import existing folder" : "New project"}</h3><div className="dialog-actions"><button type="button" onClick={() => setMode("create")}>New</button><button type="button" onClick={() => setMode("import")}>Import</button></div><div className="form-field"><label htmlFor="new-project-name">Name</label><input id="new-project-name" value={name} onChange={(event) => setName(event.target.value)} required /></div><div className="form-field"><label htmlFor="new-project-description">Description</label><input id="new-project-description" value={description} onChange={(event) => setDescription(event.target.value)} /></div><div className="form-field"><label htmlFor="new-project-visibility">Visibility</label><select id="new-project-visibility" value={visibility} onChange={(event) => setVisibility(event.target.value as "private" | "shared")}><option value="private">Private</option><option value="shared">Shared</option></select></div>{visibility === "shared" && <fieldset className="form-field"><legend>Share with family members</legend>{users.filter((item) => item.is_active && item.user_id !== ownerId).map((member) => <label key={member.user_id}><input type="checkbox" checked={newMemberIds.includes(member.user_id)} onChange={(event) => setNewMemberIds((current) => event.target.checked ? [...current, member.user_id] : current.filter((id) => id !== member.user_id))} /> {member.display_name}</label>)}</fieldset>}<div className="form-field"><label htmlFor="new-project-path">{mode === "import" ? "Existing folder" : "Parent directory (optional)"}</label><input id="new-project-path" value={rootPath} onChange={(event) => setRootPath(event.target.value)} required={mode === "import"} /></div><button>{mode === "import" ? "Import project" : "Create project"}</button></form>}
      <nav className="projects-workspace-list" aria-label="Available projects">{visibleProjects.map((item) => <button type="button" key={item.project_id} className={selectedProject?.project_id === item.project_id ? "active" : ""} onClick={() => { setShowCreate(false); setSelectedProject(item); }}><FolderKanban size={17} /><span>{item.name}<small>{item.status} · {item.visibility === "shared" ? "Shared" : "Private"}</small></span><ChevronRight size={16} /></button>)}{!projectsLoading && !projectsError && !visibleProjects.length && <p>No projects found.</p>}</nav>
      {notice && <p className="projects-workspace-notice">{notice}</p>}
    </aside>
    <section className="projects-workspace-main">{projectsLoading ? <p role="status">Loading projects…</p> : projectsError ? <div role="alert"><p>{projectsError}</p><button onClick={() => void load()}>Retry projects</button></div> : showCreate ? <div className="projects-workspace-empty"><h1>Create a project</h1><p>Fill out the project details in the sidebar.</p></div> : selectedProject && editingProject ? <><button className="work-back" onClick={() => setEditingProject(false)}>← Project activity</button><ProjectEditorPanel checksAvailable={checksAvailable} key={selectedProject.project_id} user={user} project={selectedProject} onBack={() => { setSelectedProject(null); setEditingProject(false); void load(); }} onUpdated={() => void refreshProjects(selectedProject.project_id)} onClose={onClose} /></> : <WorkOverview onCreate={() => { setOwnerId(user); setShowCreate(true); setSelectedProject(null); }} onOwnerChange={setOwnerId} active={active} initialTaskId={initialTaskId} selectionRequest={selectionRequest} refreshKey={overviewRevision} key={`${user}:${ownerId}`} user={user} ownerId={ownerId} projects={ownerProjects} users={users} onProject={(project) => { setEditingProject(false); setSelectedProject(project); }} onAgenda={onAgenda} onConversation={onConversation} onQuestions={onQuestions} />}</section>
    {selectedProject && !editingProject && !showCreate && <ProjectActivityDialog key={`${selectedProject.project_id}:${ownerId}`} project={selectedProject} user={user} ownerId={ownerId} ownerName={users.find(item => item.user_id === ownerId)?.display_name || ownerId} onClose={() => { setSelectedProject(null); setOverviewRevision(value => value + 1); }} onSettings={() => setEditingProject(true)} onDelegate={() => { const project = selectedProject; setSelectedProject(null); onDelegate(project); }} onAgenda={(id) => { setSelectedProject(null); onAgenda(id); }} onUpdated={() => void refreshProjects(selectedProject.project_id)} onDeleted={() => { setSelectedProject(null); void load(); }} />}
  </div>;
}

const SKILL_INSTRUCTIONS_MAX_LENGTH = 12_000;
const SKILL_INSTRUCTIONS_TEMPLATE = "# Purpose\n[What reusable expertise does this skill provide?]\n\n## When to use\n- [Describe the requests that should use this skill.]\n\n## Workflow\n1. [Describe the steps Alphonse should follow.]\n\n## Files and tools\n- [List useful files relative to this skill directory and explain how to use them.]\n\n## Boundaries\n- [Describe safety, privacy, authorization, and uncertainty limits.]\n\n## Response\n- [Describe what a helpful answer or result should include.]";

type SkillOverviewRecord = { id: string; bundled?: boolean; title: string; description: string; appearance?: SkillAppearance | null };
type SkillWorkspaceRecord = { appearance?: SkillAppearance | null; appearance_configured?: boolean; id: string; title: string; description: string; directory: string; editable: boolean; instructions: string; directories?: string[]; files: Array<{ path: string; size_bytes: number; text_editable: boolean }>; lifecycle: { kind: string; source?: string; owner?: string; base_revision?: string; local_revision: string; recovery_directory?: string; validation_error?: string; override?: boolean; customized: boolean; provenance_known: boolean; bundled_update_available: boolean }; bindings: Array<{ name: string; status: string }> };
export function SkillsWorkspace({ user, onClose, initialSkillId, active = true, onCalendar }: { user: string; active?: boolean; onCalendar?: OpenCalendar; onClose?: () => void; initialSkillId?: string }) {
  const [fileEditable, setFileEditable] = useState(false);
  const [fileBaseline, setFileBaseline] = useState("");
  const [fileBaselinePath, setFileBaselinePath] = useState("SKILL.md");
  const fileReadSequence = useRef(0);
  const [diagnostics, setDiagnostics] = useState<Array<{ directory: string; error: string; category: string }>>([]);
  const [skills, setSkills] = useState<SkillOverviewRecord[]>([]); const [selected, setSelected] = useState<SkillWorkspaceRecord | null>(null); const [showCreate, setShowCreate] = useState(false); const [name, setName] = useState(""); const [description, setDescription] = useState(""); const [instructions, setInstructions] = useState(""); const [filePath, setFilePath] = useState("SKILL.md"); const [fileContent, setFileContent] = useState(""); const [notice, setNotice] = useState(""); const [busy, setBusy] = useState(false);
  const selectedId = useRef<string | undefined>(initialSkillId || undefined);
  const detailSequence = useRef(0);
  const [detailLoading, setDetailLoading] = useState(false);
  const skillTabs = ["usage", "package", "appearance", "details", "instructions", "files"] as const;
  const [skillTab, setSkillTab] = useState<typeof skillTabs[number]>("usage");
  const skillTabLabels = { usage: "Usage", appearance: "Appearance", details: "Details", instructions: "Instructions", package: "Package", files: "Files" };
  const guide = selected && starterGuide({ id: selected.id, bundled: selected.lifecycle.kind === "bundled" });
  const showCalendar = guide && selected.id === "skill:family-calendar";
  const tabList = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!selected?.id || !active) return;
    tabList.current?.querySelector<HTMLButtonElement>('[aria-selected="true"]')?.focus();
  }, [selected?.id, active]);
  const load = useCallback(async (chooseId?: string) => {
    const target = chooseId || selectedId.current;
    const sequence = ++detailSequence.current;
    setDetailLoading(Boolean(target));
    try {
      const overview = await daemonRequest<{ skills: SkillOverviewRecord[]; diagnostics?: typeof diagnostics }>("skills_overview", { actor_user_id: user });
      if (sequence !== detailSequence.current) return;
      setSkills(overview.skills); setDiagnostics(overview.diagnostics || []);
      if (!target || !overview.skills.some(item => item.id === target)) { selectedId.current = undefined; setSelected(null); return; }
      selectedId.current = target;
      const result = await daemonRequest<{ skills: SkillWorkspaceRecord[]; legacy_migration_required: boolean }>("skills", { actor_user_id: user, skill_id: target });
      if (sequence !== detailSequence.current) return;
      if (result.legacy_migration_required) setNotice("Legacy resources are preserved. Review their migration report before use.");
      setSelected(result.skills[0] || null);
    } catch (cause) { if (sequence === detailSequence.current) setNotice(cause instanceof Error ? cause.message : "Skills could not be loaded."); }
    finally { if (sequence === detailSequence.current) setDetailLoading(false); }
  }, [user]);
  useEffect(() => { void load(initialSkillId); return () => { ++detailSequence.current; }; }, [load, initialSkillId]);
  const initialFileLoaded = useRef(false);
  useEffect(() => { if (!initialFileLoaded.current && selected && selected.id === initialSkillId) { initialFileLoaded.current = true; void selectFileForSkill(selected); } }, [selected, initialSkillId]);
  useEffect(() => { if (selected) { setDescription(selected.description); setInstructions(selected.instructions); } }, [selected?.id, selected?.description, selected?.instructions]);
  const create = async (event: FormEvent) => { event.preventDefault(); const createdDescription = description; const createdInstructions = instructions; setBusy(true); try { const result = await daemonRequest<{ skill: SkillWorkspaceRecord }>("create_skill", { actor_user_id: user, name, description, instructions }); setName(""); setDescription(""); setInstructions(""); setShowCreate(false); setNotice("Skill created."); await load(result.skill.id); setDescription(createdDescription); setInstructions(createdInstructions); setFilePath("SKILL.md"); void selectFileForSkill(result.skill); } catch (cause) { setNotice(cause instanceof Error ? cause.message : "Skill could not be created."); } finally { setBusy(false); } };
  const saveDescription = async () => { if (!selected) return; try { await daemonRequest("update_skill", { actor_user_id: user, skill_id: selected.id, description }); setNotice("Skill details saved."); await load(selected.id); } catch (cause) { setNotice(cause instanceof Error ? cause.message : "Skill details could not be saved."); } };
  const saveDefinition = async () => { if (!selected) return; setBusy(true); try { const result = await daemonRequest<{ content: string }>("read_skill_file", { actor_user_id: user, skill_id: selected.id, path: "SKILL.md" }); const next = result.content.replace(/(^---\s*[\s\S]*?---\s*)[\s\S]*/, (_match, frontmatter: string) => `${frontmatter}\n\n${instructions.trim()}\n`); await daemonRequest("write_skill_file", { actor_user_id: user, skill_id: selected.id, path: "SKILL.md", content: next }); setNotice("Skill definition saved."); await load(selected.id); } catch (cause) { setNotice(cause instanceof Error ? cause.message : "Definition could not be saved."); } finally { setBusy(false); } };
  const confirmFileDiscard = () => (fileContent === fileBaseline && filePath === fileBaselinePath) || window.confirm("Discard unsaved file changes?");
  const selectFile = async (path: string, discardConfirmed = false) => { if (!selected || path === filePath || (!discardConfirmed && !confirmFileDiscard())) return; const requestSequence = ++fileReadSequence.current; setFilePath(path); setFileContent(""); setFileEditable(false); try { const result = await daemonRequest<{ content: string | null; text_editable: boolean }>("read_skill_file", { actor_user_id: user, skill_id: selected.id, path }); if (requestSequence !== fileReadSequence.current) return; setFileContent(result.content || ""); setFileBaseline(result.content || ""); setFileBaselinePath(path); setFileEditable(result.text_editable); setNotice(result.text_editable ? "" : "Binary or oversized resource. Open the package folder to inspect it; text editing is unavailable."); } catch (cause) { if (requestSequence !== fileReadSequence.current) return; setNotice(cause instanceof Error ? cause.message : "File could not be opened."); } };
  const saveFile = async () => { if (!selected || !fileEditable) return; try { await daemonRequest("write_skill_file", { actor_user_id: user, skill_id: selected.id, path: filePath, content: fileContent }); setFileBaseline(fileContent); setFileBaselinePath(filePath); setNotice("File saved."); await load(selected.id); } catch (cause) { setNotice(cause instanceof Error ? cause.message : "File could not be saved."); } };
  const addFile = async () => { if (!selected || !confirmFileDiscard()) return; try { const picked = await openFileDialog({ title: "Choose a file to add to this skill", multiple: false, directory: false }); if (!picked || Array.isArray(picked)) return; setBusy(true); const result = await daemonRequest<{ path: string }>("add_skill_file", { actor_user_id: user, skill_id: selected.id, source_path: picked }); await load(selected.id); setNotice(`Added ${result.path} to ${selected.title}.`); await selectFile(result.path, true); } catch (cause) { setNotice(cause instanceof Error ? cause.message : "File could not be added."); } finally { setBusy(false); } };
  const deleteFile = async () => { if (!selected || filePath === "SKILL.md" || !window.confirm(`Delete ${filePath}?`)) return; try { await daemonRequest("delete_skill_file", { actor_user_id: user, skill_id: selected.id, path: filePath }); await load(selected.id); await selectFileForSkill(selected); } catch (cause) { setNotice(cause instanceof Error ? cause.message : "File could not be deleted."); } };
  const uninstall = async () => { if (!selected || !window.confirm(`Uninstall ${selected.title}? The installed package will be retained for recovery; data and account bindings remain.`)) return; try { await daemonRequest("delete_skill", { actor_user_id: user, skill_id: selected.id }); setSelected(null); selectedId.current = undefined; await load(); setNotice("Skill uninstalled. Recovery content and account/data bindings are retained."); } catch (cause) { setNotice(cause instanceof Error ? cause.message : "Skill could not be uninstalled."); } };
  const openSkillFolder = async (item: SkillWorkspaceRecord) => { try { await showInFinder(item.directory); } catch (cause) { setNotice(cause instanceof Error ? cause.message : "Skill folder could not be opened."); } };
  const exportSkill = async () => { if (!selected) return; try { const picked = await openFileDialog({ title: "Choose a folder for the exported skill package", multiple: false, directory: true }); if (!picked || Array.isArray(picked)) return; const result = await daemonRequest<{ directory: string }>("export_skill", { actor_user_id: user, skill_id: selected.id, destination_directory: picked }); setNotice(`Exported to ${result.directory}`); } catch (cause) { setNotice(cause instanceof Error ? cause.message : "Skill could not be exported."); } };
  const installOrUpdate = async (update = false, resolution = "") => {
    if (update && !selected) return;
    try {
      const picked = await openFileDialog({ title: update ? "Choose the updated skill package" : "Choose a skill package containing SKILL.md", multiple: false, directory: true });
      if (!picked || Array.isArray(picked)) return;
      setBusy(true);
      const result = await daemonRequest<{ skill: SkillWorkspaceRecord }>(update ? "replace_skill" : "install_skill", { actor_user_id: user, skill_id: selected?.id, source_directory: picked, resolution });
      await load(result.skill.id);
      await selectFileForSkill(result.skill);
      setShowCreate(false);
      setNotice(update ? "Package updated. Previous content is retained for recovery; account and data bindings are preserved." : "Skill installed.");
    } catch (cause) { setNotice(cause instanceof Error ? cause.message : "Package could not be installed."); }
    finally { setBusy(false); }
  };
  const customize = async () => { if (!selected) return; setBusy(true); try { await daemonRequest("customize_skill", { actor_user_id: user, skill_id: selected.id }); await load(selected.id); setNotice("Household copy created. Its instructions and resources are ready to edit."); } catch (cause) { setNotice(cause instanceof Error ? cause.message : "Customization failed."); } finally { setBusy(false); } };
  const startCreate = () => { if (selected && !confirmFileDiscard()) return; ++detailSequence.current; setDetailLoading(false); selectedId.current = undefined; ++fileReadSequence.current; setName(""); setDescription(""); setInstructions(""); setSelected(null); setShowCreate(true); setNotice(""); };
  return <div className="projects-workspace skills-workspace" data-detail={Boolean(selected || showCreate) && Boolean(onClose)}><aside className="projects-workspace-sidebar"><header className="projects-workspace-heading">{onClose && <button className="back-button" onClick={() => { if (!selected || confirmFileDiscard()) onClose(); }}>← All skills</button>}<h2>Skills</h2><button disabled={busy} onClick={() => void installOrUpdate()}>Install package</button><button onClick={() => showCreate ? setShowCreate(false) : startCreate()}>{showCreate ? "Cancel" : "+ New skill"}</button></header>
    <nav className="projects-workspace-list" aria-label="Available skills">{skills.map((item) => <button type="button" key={item.id} className={selected?.id === item.id ? "active" : ""} onClick={() => { if (selected?.id === item.id && !showCreate) return; if (selected && !confirmFileDiscard()) return; setShowCreate(false); setSelected(null); selectedId.current = item.id; setSkillTab("usage"); void load(item.id).then(() => { if (selectedId.current === item.id) void selectFileForSkill(item); }); }}><Sparkles size={17} /><span>{starterGuide(item)?.title ?? item.title}<small>{starterGuide(item)?.example ?? item.description}</small></span><ChevronRight size={16} /></button>)}{!skills.length && <p>No skills installed.</p>}</nav><LegacyMigrationPreview user={user} />{diagnostics.map((item) => <p role="status" key={item.directory}>Package unavailable ({item.category}): {item.directory} · {item.error}</p>)}{notice && <p className="projects-workspace-notice">{notice}</p>}</aside>
    <section className="projects-workspace-main">{showCreate ? <article className="skill-editor skill-create-editor"><header><div><p className="eyebrow">New skill</p><h1>Create a skill</h1><p>Keep the instructions focused so Alphonse can load them alongside other relevant skills.</p></div></header><form onSubmit={(event) => void create(event)}><section><h2>Skill name</h2><label htmlFor="new-skill-name">Use a short lowercase name with hyphens between words.</label><input id="new-skill-name" value={name} onChange={(event) => setName(limitSkillText(event.target.value, SKILL_NAME_MAX_LENGTH))} placeholder="family-doctor" required /><small className="skill-character-count">{skillTextLength(name)}/{SKILL_NAME_MAX_LENGTH} characters</small></section><section><h2>Description</h2><label htmlFor="new-skill-description">Summarize the skill’s expertise and when Alphonse should use it.</label><textarea id="new-skill-description" value={description} onChange={(event) => setDescription(limitSkillText(event.target.value, SKILL_DESCRIPTION_MAX_LENGTH))} placeholder="Family health guidance, medical history, medications, and appointments. Use for health records or family medical questions." required rows={3} /><small className="skill-character-count">{skillTextLength(description)}/{SKILL_DESCRIPTION_MAX_LENGTH} characters</small></section><section><h2>Instructions</h2><label htmlFor="new-skill-instructions">Describe a practical workflow, relevant files, tools, and boundaries. Alphonse’s authoring limit is 12,000 characters.</label><textarea id="new-skill-instructions" className="skill-instructions-input" value={instructions} onChange={(event) => setInstructions(event.target.value)} maxLength={SKILL_INSTRUCTIONS_MAX_LENGTH} placeholder={SKILL_INSTRUCTIONS_TEMPLATE} required rows={18} /><small className="skill-character-count">{instructions.length}/{SKILL_INSTRUCTIONS_MAX_LENGTH} characters</small></section><div className="dialog-actions"><button type="submit" disabled={busy || !name.trim() || !description.trim() || !instructions.trim()}>Create skill</button></div></form></article> : selected ? <article className="skill-editor"><div className="skill-section-nav" ref={tabList} role="tablist" aria-label="Skill sections">{skillTabs.map((tab, index) => <button type="button" role="tab" id={`skill-tab-${tab}`} key={tab} aria-selected={skillTab === tab} aria-controls={`skill-panel-${tab}`} tabIndex={skillTab === tab ? 0 : -1} onClick={() => setSkillTab(tab)} onKeyDown={(event) => { let next = index; if (event.key === "ArrowRight") next = (index + 1) % skillTabs.length; else if (event.key === "ArrowLeft") next = (index + skillTabs.length - 1) % skillTabs.length; else if (event.key === "Home") next = 0; else if (event.key === "End") next = skillTabs.length - 1; else return; event.preventDefault(); setSkillTab(skillTabs[next]); document.getElementById(`skill-tab-${skillTabs[next]}`)?.focus(); }}>{skillTabLabels[tab]}</button>)}</div><header><div><p className="eyebrow">{guide ? "Built-in skill" : "Installed skill"}</p><div className="skill-title-row"><h1>{guide?.title ?? selected.title}</h1><button type="button" className="skill-open-folder" aria-label={`Open ${selected.title} folder in Finder`} title="Open skill folder in Finder" onClick={() => void openSkillFolder(selected)}><FolderOpen size={17} /></button></div><p>{guide?.scope ?? selected.description}</p>
      </div></header>
      <div role="tabpanel" id="skill-panel-usage" aria-labelledby="skill-tab-usage" hidden={skillTab !== "usage"}>
        {showCalendar && skillTab === "usage" && <CalendarSetup user={user} active={active} onOpen={onCalendar} />}
        <section className="skill-usage">
          <h2>Try in Conversation</h2>
          <p>Use the <code>{selected.title}</code> skill. {guide?.example ?? "Walk me through what you can help with."}</p>
          {guide && !showCalendar && <small>{guide.available} · No account needed for a draft</small>}
        </section>
      </div>
      <div role="tabpanel" id="skill-panel-appearance" aria-labelledby="skill-tab-appearance" hidden={skillTab !== "appearance"}><SkillAppearanceSettings user={user} skill={selected} onSaved={() => load(selected.id)} /></div><section role="tabpanel" id="skill-panel-details" aria-labelledby="skill-tab-details" hidden={skillTab !== "details"}><h2>Skill details</h2><label>Description<input disabled={!selected.editable} value={description} onChange={(event) => setDescription(limitSkillText(event.target.value, SKILL_DESCRIPTION_MAX_LENGTH))} /></label><button onClick={() => void saveDescription()} disabled={busy || !selected.editable}>Save details</button></section><section role="tabpanel" id="skill-panel-instructions" aria-labelledby="skill-tab-instructions" hidden={skillTab !== "instructions"}><h2>Instructions</h2><textarea aria-label="Skill instructions" disabled={!selected.editable} value={instructions} onChange={(event) => setInstructions(event.target.value)} rows={12} /><button onClick={() => void saveDefinition()} disabled={busy || !selected.editable}>Save definition</button></section><section role="tabpanel" id="skill-panel-package" aria-labelledby="skill-tab-package" hidden={skillTab !== "package"}><h2>Package status</h2><button className="secondary" onClick={() => void exportSkill()}>Export package</button>{selected.editable && <button className="secondary" onClick={() => void uninstall()}>Uninstall</button>}{selected.lifecycle.validation_error && <p role="alert">Package validation: {selected.lifecycle.validation_error}</p>}<p>{selected.lifecycle.kind === "bundled" ? "Bundled default" : (selected.lifecycle.override || selected.lifecycle.customized) ? "Household customization" : "Installed package"}{selected.lifecycle.bundled_update_available ? " · Bundled update available" : ""}</p><p>Source: {selected.lifecycle.source || selected.directory}</p><p>Revision: {selected.lifecycle.local_revision}</p>{selected.lifecycle.base_revision && <p>Base revision: {selected.lifecycle.base_revision}</p>}{selected.lifecycle.owner && <p>Owner: {selected.lifecycle.owner} · Household package</p>}{selected.lifecycle.recovery_directory && <button className="secondary" onClick={() => void showInFinder(selected.lifecycle.recovery_directory!).catch(cause => setNotice(String(cause)))}>Open recovery folder</button>}{!selected.lifecycle.provenance_known && <p>Legacy package: base revision is unknown. Updates require an explicit replacement choice.</p>}<p>Live data and account credentials remain in their separate stores. Recovery copies are retained outside the portable package.</p>{!selected.editable ? <button disabled={busy} onClick={() => void customize()}>Customize for household</button> : <><button disabled={busy} onClick={() => void installOrUpdate(true)}>Update package</button>{selected.lifecycle.customized && <button disabled={busy} className="secondary" onClick={() => { if (window.confirm("Accept upstream content and replace local edits? A recovery copy will be retained.")) void installOrUpdate(true, "accept-upstream"); }}>Accept upstream replacement…</button>}</>}{showCalendar ? <button type="button" onClick={() => setSkillTab("usage")}>Review Calendar access in Usage</button> : <><h3>Account and dependency availability</h3>{selected.bindings.length ? selected.bindings.map(binding => <p key={binding.name}>{binding.name}: {binding.status.replace(/^skill_binding_/, "").replaceAll("_", " ")}</p>) : <p>No account or data choices configured for this member. Check compatibility and package instructions for additional prerequisites; installation does not verify arbitrary script dependencies.</p>}</>}</section><section role="tabpanel" id="skill-panel-files" aria-labelledby="skill-tab-files" hidden={skillTab !== "files"}><div className="skill-files-heading"><h2>Package files and metadata</h2><p>Edit supported frontmatter in SKILL.md. Use relative paths for nested resources. Binary assets are preserved and can be inspected in the package folder.</p>{selected.editable && <><button type="button" className="secondary" disabled={busy} onClick={() => void addFile()}>+ Import file</button><button type="button" className="secondary" disabled={busy} onClick={() => { if (!confirmFileDiscard()) return; ++fileReadSequence.current; setFilePath("references/new-file.md"); setFileContent(""); setFileBaseline(""); setFileBaselinePath(""); setFileEditable(true); }}>+ New text file</button></>}</div><div className="skill-file-browser"><SkillFileTree key={selected.id} files={selected.files} directories={selected.directories || []} selectedPath={filePath} onSelect={path => void selectFile(path)} /><div className="skill-file-editor"><input aria-label="File path" disabled={!selected.editable} value={filePath} onChange={(event) => setFilePath(event.target.value)} /><textarea aria-label="File contents" disabled={!selected.editable || !fileEditable} value={fileContent} onChange={(event) => setFileContent(event.target.value)} rows={12} /><div className="dialog-actions">{selected.editable && <button disabled={busy || !fileEditable} onClick={() => void saveFile()}>Save file</button>}{selected.editable && filePath !== "SKILL.md" && <button className="secondary" onClick={() => void deleteFile()}>Delete file</button>}</div></div></div></section></article> : <div className="projects-workspace-empty"><Sparkles size={36} /><h1>{detailLoading ? "Loading skill…" : "Choose a skill"}</h1><p>{detailLoading ? "Loading package details and files." : "Select a skill to inspect its instructions, metadata, resources and household customization."}</p></div>}
    {!showCreate && !selected && !detailLoading && <div className="skill-global-appearance"><SkillAppearanceSettings user={user} skill={null} onSaved={() => load()} /></div>}</section>
  </div>;
  async function selectFileForSkill(item: Pick<SkillWorkspaceRecord, "id">) { const requestSequence = ++fileReadSequence.current; setFileEditable(false); setFileContent(""); setFilePath("SKILL.md"); try { const result = await daemonRequest<{ content: string | null; text_editable: boolean }>("read_skill_file", { actor_user_id: user, skill_id: item.id, path: "SKILL.md" }); if (requestSequence !== fileReadSequence.current) return; setFilePath("SKILL.md"); setFileContent(result.content || ""); setFileBaseline(result.content || ""); setFileBaselinePath("SKILL.md"); setFileEditable(result.text_editable); } catch { if (requestSequence === fileReadSequence.current) setFileEditable(false); } }
}

function ProjectEditorPanel({ user, checksAvailable, project, onBack, onUpdated, onClose }: { user: string; checksAvailable: boolean; project: ManagedProject; onBack: () => void; onUpdated: () => void; onClose: () => void }) {
  const [name, setName] = useState(project.name); const [description, setDescription] = useState(project.description); const [visibility, setVisibility] = useState(project.visibility); const [status, setStatus] = useState(project.status); const [members, setMembers] = useState<ManagedUser[]>([]); const [memberIds, setMemberIds] = useState<string[]>([]); const [config, setConfig] = useState<ProjectConfig>({ scope: "", goals: [], duration: { ongoing: true, start_date: null, end_date: null }, directory_structure: [] }); const [files, setFiles] = useState<Array<{ name: string; kind: string }>>([]); const [confirmation, setConfirmation] = useState(""); const [notice, setNotice] = useState("");
  const loadFiles = async () => { const result = await daemonRequest<{ files: Array<{ name: string; kind: string }> }>("project_files", { user, project_id: project.project_id }); setFiles(result.files); };
  useEffect(() => { void Promise.all([daemonRequest<{ config: Record<string, unknown> }>("project_config", { user, project_id: project.project_id }), daemonRequest<{ users: ManagedUser[] }>("users"), daemonRequest<{ members: string[] }>("project_members", { project_id: project.project_id }), daemonRequest<{ files: Array<{ name: string; kind: string }> }>("project_files", { user, project_id: project.project_id })]).then(([cfg, allUsers, selected, projectFiles]) => { const duration = cfg.config.duration && typeof cfg.config.duration === "object" ? cfg.config.duration as Record<string, unknown> : {}; setConfig({ scope: String(cfg.config.scope || ""), goals: Array.isArray(cfg.config.goals) ? cfg.config.goals.map(String) : [], duration: { ongoing: duration.ongoing !== false, start_date: typeof duration.start_date === "string" ? duration.start_date : null, end_date: typeof duration.end_date === "string" ? duration.end_date : null }, directory_structure: Array.isArray(cfg.config.directory_structure) ? cfg.config.directory_structure.map(String) : [] }); setMembers(allUsers.users); setMemberIds(selected.members); setFiles(projectFiles.files); }).catch((cause: unknown) => setNotice(cause instanceof Error ? cause.message : "Project settings could not be loaded.")); }, [project.project_id, user]);
  const addFiles = async () => { try { const selected = await openFileDialog({ title: "Add files to this project", multiple: true, directory: false }); const paths = selected ? (Array.isArray(selected) ? selected : [selected]) : []; if (!paths.length) return; await daemonRequest("copy_desktop_project_files", { user, project_id: project.project_id, source_paths: paths }); await loadFiles(); setNotice("Project files added."); } catch (cause) { setNotice(cause instanceof Error ? cause.message : "Project files could not be added."); } };
  const removeFile = async (fileName: string) => { if (!window.confirm(`Remove ${fileName} from this project folder?`)) return; try { await daemonRequest("remove_project_file", { user, project_id: project.project_id, name: fileName }); await loadFiles(); setNotice(`${fileName} removed.`); } catch (cause) { setNotice(cause instanceof Error ? cause.message : "Project file could not be removed."); } };
  const save = async () => { try { await daemonRequest("update_project", { user, project_id: project.project_id, name, description, visibility, member_user_ids: visibility === "shared" ? memberIds : [] }); await daemonRequest("save_project_config", { user, project_id: project.project_id, config }); setNotice("Project settings saved."); onUpdated(); } catch (cause) { setNotice(cause instanceof Error ? cause.message : "Project settings could not be saved."); } };
  const lifecycle = async (nextStatus: "active" | "paused" | "completed" | "archived") => { try { await daemonRequest("set_project_status", { user, project_id: project.project_id, status: nextStatus }); setStatus(nextStatus); setNotice(`Project marked ${nextStatus}.`); onUpdated(); } catch (cause) { setNotice(cause instanceof Error ? cause.message : "Project status could not be changed."); } };
  const remove = async () => { try { await daemonRequest("delete_project", { user, project_id: project.project_id, confirmation }); setNotice("Project removed from Alphonse."); onBack(); } catch (cause) { setNotice(cause instanceof Error ? cause.message : "Project could not be removed."); } };
  const archived = status === "archived";
  return <div className="project-editor">
    <header className="project-editor-header"><div><p className="eyebrow">Project</p><h1>{project.name}</h1></div><button className="secondary" onClick={onClose}>Back to Work</button></header>
    <section className="project-detail"><div className="form-field"><label htmlFor="project-name">Name</label><input id="project-name" disabled={archived} value={name} onChange={(event) => setName(event.target.value)} /></div><div className="form-field"><label htmlFor="project-description">Description</label><input id="project-description" disabled={archived} value={description} onChange={(event) => setDescription(event.target.value)} /></div><div className="form-field"><label htmlFor="project-visibility">Visibility</label><select id="project-visibility" disabled={archived} value={visibility} onChange={(event) => setVisibility(event.target.value as "private" | "shared")}><option value="private">Private</option><option value="shared">Selected family members</option></select></div>{visibility === "shared" && <fieldset className="form-field"><legend>Shared with</legend>{members.map((member) => member.is_active && member.user_id !== project.owner_user_id && <label key={member.user_id}><input type="checkbox" checked={memberIds.includes(member.user_id)} onChange={(event) => setMemberIds((current) => event.target.checked ? [...current, member.user_id] : current.filter((id) => id !== member.user_id))} /> {member.display_name}</label>)}</fieldset>}<div className="form-field task-readonly"><label>Owner user</label><output>👤 {project.owner?.display_name || project.owner_user_id}</output><small>{project.owner_user_id}</small></div><div className="form-field task-readonly"><label>Project directory</label><output>{project.root_path}</output><button type="button" className="secondary" onClick={() => void showInFinder(project.root_path).catch((cause: unknown) => setNotice(cause instanceof Error ? cause.message : "Project folder could not be opened."))}>Open folder in Finder</button><small>Legacy project_context.md is preserved and excluded from prompts.</small></div><div className="form-field"><label htmlFor="project-scope">Scope</label><textarea id="project-scope" disabled={archived} rows={4} value={config.scope} onChange={(event) => setConfig((current) => ({ ...current, scope: event.target.value }))} /></div><div className="form-field"><label htmlFor="project-goals">Goals (one per line)</label><textarea id="project-goals" disabled={archived} rows={5} value={config.goals.join("\n")} onChange={(event) => setConfig((current) => ({ ...current, goals: event.target.value.split("\n").map((item) => item.trim()).filter(Boolean) }))} /></div><fieldset className="form-field"><legend>Duration</legend><label><input type="checkbox" checked={config.duration.ongoing} disabled={archived} onChange={(event) => setConfig((current) => ({ ...current, duration: { ...current.duration, ongoing: event.target.checked } }))} /> Ongoing</label><label htmlFor="project-start-date">Start date</label><input id="project-start-date" type="date" disabled={archived} value={config.duration.start_date || ""} onChange={(event) => setConfig((current) => ({ ...current, duration: { ...current.duration, start_date: event.target.value || null } }))} /><label htmlFor="project-end-date">End date</label><input id="project-end-date" type="date" disabled={archived} value={config.duration.end_date || ""} onChange={(event) => setConfig((current) => ({ ...current, duration: { ...current.duration, end_date: event.target.value || null } }))} /></fieldset><div className="form-field"><label htmlFor="project-structure">Directory structure (one relative path per line)</label><textarea id="project-structure" disabled={archived} rows={5} value={config.directory_structure.join("\n")} onChange={(event) => setConfig((current) => ({ ...current, directory_structure: event.target.value.split("\n").map((item) => item.trim()).filter(Boolean) }))} /></div><div className="form-field"><label htmlFor="project-status">Lifecycle</label><select id="project-status" value={status} onChange={(event) => void lifecycle(event.target.value as "active" | "paused" | "completed" | "archived")}><option value="active">Active</option><option value="paused">Paused</option><option value="completed">Completed</option><option value="archived">Archived</option></select></div><div className="dialog-actions"><button onClick={() => void save()}>Save changes</button></div><div className="form-field destructive-action"><label htmlFor="project-delete-confirmation">Type the project ID to remove it</label><input id="project-delete-confirmation" value={confirmation} placeholder={project.project_id} onChange={(event) => setConfirmation(event.target.value)} /><button disabled={confirmation !== project.project_id} onClick={() => void remove()}>Remove from Alphonse</button></div></section>
    <section className="project-detail"><h3>Project files</h3><button type="button" disabled={archived} onClick={() => void addFiles()}>Add files</button>{files.length ? <ul>{files.map((file) => <li key={file.name}>{file.name} <button type="button" className="secondary" disabled={archived} onClick={() => void removeFile(file.name)}>Remove</button></li>)}</ul> : <p>No project files yet.</p>}</section>
    {checksAvailable && <ProjectCheckPanel projectId={project.project_id} identity={user} readOnly={archived} />}
    <p>{notice}</p>
  </div>;
}

export function IntegrationsWorkspace({ user, isAdmin, active = true, calendarRequested, outlookRequested, onOutlookOpened, gmailRequested, onGmailOpened, diagnosticTarget, onCompleteDiagnostic, onReturnDiagnostic, mcpSetupRequest, onCancelMcpSetup, onConversation }: {
  user: string; isAdmin: boolean; active?: boolean; calendarRequested?: CalendarCapability; outlookRequested?: boolean; onOutlookOpened?: () => void;
  gmailRequested?: boolean; onGmailOpened?: () => void;
  diagnosticTarget?: DiagnosticSettingsTarget; onCompleteDiagnostic?: (actionId: string) => void; onReturnDiagnostic?: () => void;
  mcpSetupRequest?: McpSetupRequest; onCancelMcpSetup?: () => void; onConversation?: () => void;
}) {
  const [selected, setSelected] = useState<"telegram" | "discord" | null>(null);
  const [statuses, setStatuses] = useState<Record<string, boolean> | null>(null);
  const [statusError, setStatusError] = useState(false);
  const refresh = useCallback(async () => {
    try {
      const result = await daemonRequest<{ integrations: Array<{ provider_key: string; integration: Record<string, unknown> | null }> }>("integrations");
      setStatuses(Object.fromEntries(result.integrations.map(item => [item.provider_key, Boolean(item.integration?.enabled)])));
      setStatusError(false);
    } catch { setStatuses(null); setStatusError(true); }
  }, []);
  useEffect(() => { if (active) void refresh(); }, [active, refresh]);
  useEffect(() => { if (outlookRequested || gmailRequested || mcpSetupRequest) setSelected(null); }, [outlookRequested, gmailRequested, mcpSetupRequest]);
  if (selected && isAdmin) return <section className="integration-detail">
    <button className="integration-back" onClick={() => { setSelected(null); void refresh(); }}>← All integrations</button>
    {selected === "telegram" ? <IntegrationsSettingsSection user={user} /> : <DiscordIntegrationSettingsSection user={user} />}
  </section>;
  const messaging = <section className="mcp-section" aria-labelledby="integration-messaging-title">
    <div className="mcp-section-heading"><h2 id="integration-messaging-title">Household messaging</h2></div>
    <div className="mcp-card">{(["telegram", "discord"] as const).map(id => {
      const name = id === "telegram" ? "Telegram" : "Discord";
      const enabled = statuses?.[id] ?? false;
      const status = statuses ? enabled ? "Enabled" : id in statuses ? "Not enabled" : "Signed out"
        : statusError ? "Status unavailable" : "Checking status…";
      return <article className="mcp-row" key={id}>
        <IntegrationIcon service={id} /><div><h3>{name}</h3><small>Household channel</small></div>
        <div className="mcp-row-actions"><McpStatus label={status} tone={enabled ? undefined : "neutral"} />
          {isAdmin && <button type="button" data-manage-channel={id} aria-label={`Manage ${name}`} onClick={() => setSelected(id)}>Manage</button>}
        </div>
      </article>;
    })}</div>
  </section>;
  const renderOverview = (start: ReactNode) => <OptionalAccounts identity={user} initialCalendar={calendarRequested} messaging={messaging}
    outlookRequested={outlookRequested} onOutlookOpened={onOutlookOpened} gmailRequested={gmailRequested} onGmailOpened={onGmailOpened} diagnosticTarget={diagnosticTarget} onCompleteDiagnostic={onCompleteDiagnostic} onReturnDiagnostic={onReturnDiagnostic} onConversation={onConversation} integrationsOverview={start} />;
  return isAdmin ? <McpIntegrations active={active} setupRequest={mcpSetupRequest} renderOverview={renderOverview} onCancelSetup={onCancelMcpSetup} />
    : renderOverview(<IntegrationsHeading />);
}

function IntegrationsSettingsSection({ user }: { user: string }) {
  const [integrationId, setIntegrationId] = useState("telegram-home"); const [displayName, setDisplayName] = useState("Telegram");
  const [token, setToken] = useState(""); const [telegramUserId, setTelegramUserId] = useState(""); const [allowedChatIds, setAllowedChatIds] = useState("");
  const [pollInterval, setPollInterval] = useState("1"); const [enabled, setEnabled] = useState(false); const [presenceEnabled, setPresenceEnabled] = useState(true); const [notice, setNotice] = useState("");
  useEffect(() => { void daemonRequest<{ integrations: Array<{ provider_key: string; integration: Record<string, unknown> | null }> }>("integrations").then((result) => {
    const integration = result.integrations.find((item) => item.provider_key === "telegram")?.integration; if (!integration) return;
    const config = (integration.config as Record<string, unknown> | undefined) ?? {};
    setIntegrationId(String(integration.integration_id || "telegram-home")); setDisplayName(String(integration.display_name || "Telegram")); setEnabled(Boolean(integration.enabled));
    setTelegramUserId(String(config.telegram_user_id || "")); setAllowedChatIds(Array.isArray(config.allowed_chat_ids) ? config.allowed_chat_ids.join(", ") : "");
    setPollInterval(String(config.poll_interval_sec || 1)); setPresenceEnabled(config.presence_enabled !== false);
  }).catch((cause: unknown) => setNotice(cause instanceof Error ? cause.message : "Telegram settings unavailable")); }, []);
  const save = async () => { try { await daemonRequest("save_telegram_integration", { user, values: { integration_id: integrationId, display_name: displayName, enabled, bot_token: token, telegram_user_id: telegramUserId, allowed_chat_ids: allowedChatIds, poll_interval_sec: pollInterval, presence_enabled: presenceEnabled } }); setToken(""); setNotice("Saved and integrations restarted."); } catch (cause) { setNotice(cause instanceof Error ? cause.message : "Save failed"); } };
  return <><section className="settings-panel">
    <h3>Telegram integration</h3>
    <div className="form-field">
      <label htmlFor="telegram-integration-id">Integration ID</label>
      <input id="telegram-integration-id" value={integrationId} onChange={(event) => setIntegrationId(event.target.value)} />
    </div>
    <div className="form-field">
      <label htmlFor="telegram-display-name">Display name</label>
      <input id="telegram-display-name" value={displayName} onChange={(event) => setDisplayName(event.target.value)} />
    </div>
    <div className="form-field">
      <label htmlFor="telegram-bot-token">Bot token <span className="field-help" title="Create this token with Telegram's @BotFather. Leave this field blank to keep the token already saved for this integration.">?</span></label>
      <input id="telegram-bot-token" type="password" value={token} onChange={(event) => setToken(event.target.value)} placeholder="Leave blank to keep the current token" autoComplete="new-password" />
    </div>
    <div className="form-field">
      <label htmlFor="telegram-user-id">Telegram user ID <span className="field-help" title="The Telegram numeric user ID to associate with the currently selected Alphonse user.">?</span></label>
      <input id="telegram-user-id" value={telegramUserId} onChange={(event) => setTelegramUserId(event.target.value)} />
    </div>
    <div className="form-field">
      <label htmlFor="telegram-allowed-chat-ids">Allowed chat IDs <span className="field-help" title="Enter one or more Telegram chat IDs, separated by commas. Leave empty to allow all chats.">?</span></label>
      <input id="telegram-allowed-chat-ids" value={allowedChatIds} onChange={(event) => setAllowedChatIds(event.target.value)} placeholder="123456, -1001234567890" />
    </div>
    <div className="form-field">
      <label htmlFor="telegram-poll-interval">Poll interval (seconds) <span className="field-help" title="How often Alphonse checks Telegram for new messages. Use a positive number; the default is 1 second.">?</span></label>
      <input id="telegram-poll-interval" inputMode="decimal" value={pollInterval} onChange={(event) => setPollInterval(event.target.value)} />
    </div>
    <div className="form-field checkbox-field">
      <label htmlFor="telegram-enabled"><input id="telegram-enabled" type="checkbox" checked={enabled} onChange={(event) => setEnabled(event.target.checked)} /> Enable Telegram integration</label>
      <small>Starts the Telegram bridge to receive messages and send replies. A bot token is required.</small>
    </div>
    <div className="form-field checkbox-field">
      <label htmlFor="telegram-presence-enabled"><input id="telegram-presence-enabled" type="checkbox" checked={presenceEnabled} onChange={(event) => setPresenceEnabled(event.target.checked)} /> Show Telegram presence</label>
      <small>Shows typing indicators and status reactions while Alphonse is working on a Telegram message.</small>
    </div>
    <button onClick={() => void save()}>Save integration</button><p>{notice}</p>
  </section></>;
}

function DiscordIntegrationSettingsSection({ user }: { user: string }) {
  const [integrationId, setIntegrationId] = useState("discord-home"); const [displayName, setDisplayName] = useState("Discord");
  const [token, setToken] = useState(""); const [discordUserId, setDiscordUserId] = useState(""); const [allowedGuildIds, setAllowedGuildIds] = useState(""); const [allowedChannelIds, setAllowedChannelIds] = useState("");
  const [enabled, setEnabled] = useState(false); const [presenceEnabled, setPresenceEnabled] = useState(true); const [notice, setNotice] = useState("");
  useEffect(() => { void daemonRequest<{ integrations: Array<{ provider_key: string; integration: Record<string, unknown> | null }> }>("integrations").then((result) => {
    const integration = result.integrations.find((item) => item.provider_key === "discord")?.integration; if (!integration) return;
    const config = (integration.config as Record<string, unknown> | undefined) ?? {};
    setIntegrationId(String(integration.integration_id || "discord-home")); setDisplayName(String(integration.display_name || "Discord")); setEnabled(Boolean(integration.enabled));
    setDiscordUserId(String(config.discord_user_id || "")); setAllowedGuildIds(Array.isArray(config.allowed_guild_ids) ? config.allowed_guild_ids.join(", ") : ""); setAllowedChannelIds(Array.isArray(config.allowed_channel_ids) ? config.allowed_channel_ids.join(", ") : ""); setPresenceEnabled(config.presence_enabled !== false);
  }).catch((cause: unknown) => setNotice(cause instanceof Error ? cause.message : "Discord settings unavailable")); }, []);
  const save = async () => { try { await daemonRequest("save_discord_integration", { user, values: { integration_id: integrationId, display_name: displayName, enabled, bot_token: token, discord_user_id: discordUserId, allowed_guild_ids: allowedGuildIds, allowed_channel_ids: allowedChannelIds, presence_enabled: presenceEnabled } }); setToken(""); setNotice("Saved and integrations restarted."); } catch (cause) { setNotice(cause instanceof Error ? cause.message : "Save failed"); } };
  return <section className="settings-panel">
    <h3>Discord integration</h3>
    <div className="form-field"><label htmlFor="discord-integration-id">Integration ID</label><input id="discord-integration-id" value={integrationId} onChange={(event) => setIntegrationId(event.target.value)} /></div>
    <div className="form-field"><label htmlFor="discord-display-name">Display name</label><input id="discord-display-name" value={displayName} onChange={(event) => setDisplayName(event.target.value)} /></div>
    <div className="form-field"><label htmlFor="discord-bot-token">Bot token <span className="field-help" title="Create a bot token in the Discord Developer Portal. Leave blank to keep the saved token.">?</span></label><input id="discord-bot-token" type="password" value={token} onChange={(event) => setToken(event.target.value)} placeholder="Leave blank to keep the current token" autoComplete="new-password" /></div>
    <div className="form-field"><label htmlFor="discord-user-id">Discord user ID <span className="field-help" title="The Discord user ID to associate with the selected Alphonse user.">?</span></label><input id="discord-user-id" value={discordUserId} onChange={(event) => setDiscordUserId(event.target.value)} /></div>
    <div className="form-field"><label htmlFor="discord-allowed-guild-ids">Allowed guild IDs <span className="field-help" title="Optional comma-separated allow-list. Leave blank to allow every guild the bot can read.">?</span></label><input id="discord-allowed-guild-ids" value={allowedGuildIds} onChange={(event) => setAllowedGuildIds(event.target.value)} placeholder="123456789012345678" /></div>
    <div className="form-field"><label htmlFor="discord-allowed-channel-ids">Allowed channel IDs <span className="field-help" title="Optional comma-separated allow-list. Leave blank to allow every readable channel.">?</span></label><input id="discord-allowed-channel-ids" value={allowedChannelIds} onChange={(event) => setAllowedChannelIds(event.target.value)} placeholder="123456789012345678" /></div>
    <div className="form-field checkbox-field"><label htmlFor="discord-enabled"><input id="discord-enabled" type="checkbox" checked={enabled} onChange={(event) => setEnabled(event.target.checked)} /> Enable Discord integration</label><small>Starts the Discord Gateway bridge. A bot token and Message Content Intent are required.</small></div>
    <div className="form-field checkbox-field"><label htmlFor="discord-presence-enabled"><input id="discord-presence-enabled" type="checkbox" checked={presenceEnabled} onChange={(event) => setPresenceEnabled(event.target.checked)} /> Show Discord presence</label><small>Shows typing indicators and status reactions while Alphonse is working.</small></div>
    <button onClick={() => void save()}>Save integration</button><p>{notice}</p>
  </section>;
}

type AutomationCatalog = { workers: Array<{ worker_id: string; display_name: string; allowed_event_types: string[]; enabled: boolean }>; event_types: Array<{ event_type: string; version: string; schema: Record<string, unknown>; max_history: number; enabled: boolean }>; automations: Array<{ automation_id: string; name: string; trigger_kind: string; trigger: { event_type?: string; event_version?: string; filters?: Record<string, unknown> }; status: string }>; events: Array<{ source_event_id: string; event_type: string; event_version: string; occurred_at: string; payload: Record<string, unknown>; dispatch_count: number }> };

function AutomationsSettingsSection({ user }: { user: string }) {
  const [catalog, setCatalog] = useState<AutomationCatalog | null>(null); const [notice, setNotice] = useState("");
  const [workerId, setWorkerId] = useState(""); const [workerName, setWorkerName] = useState(""); const [workerTypes, setWorkerTypes] = useState("");
  const [eventType, setEventType] = useState(""); const [eventVersion, setEventVersion] = useState("1"); const [schema, setSchema] = useState('{"type":"object"}'); const [maxHistory, setMaxHistory] = useState("500");
  const [automationName, setAutomationName] = useState(""); const [automationPrompt, setAutomationPrompt] = useState(""); const [automationType, setAutomationType] = useState(""); const [automationVersion, setAutomationVersion] = useState("1"); const [filters, setFilters] = useState("{}");
  const load = async () => { try { setCatalog(await daemonRequest<AutomationCatalog>("automation_catalog")); } catch (cause) { setNotice(cause instanceof Error ? cause.message : "Automations unavailable"); } };
  useEffect(() => { void load(); }, []);
  const saveWorker = async () => { try { await daemonRequest("register_event_worker", { worker_id: workerId, display_name: workerName, allowed_event_types: workerTypes.split(",").map((item) => item.trim()).filter(Boolean), enabled: true }); setNotice("Worker registered."); setWorkerId(""); setWorkerName(""); setWorkerTypes(""); await load(); } catch (cause) { setNotice(cause instanceof Error ? cause.message : "Worker save failed"); } };
  const saveEventType = async () => { try { await daemonRequest("register_event_type", { event_type: eventType, version: eventVersion, schema: JSON.parse(schema), max_history: Number(maxHistory), enabled: true }); setNotice("Event type registered."); setEventType(""); await load(); } catch (cause) { setNotice(cause instanceof Error ? cause.message : "Event type save failed"); } };
  const saveAutomation = async () => { try { await daemonRequest("create_event_automation", { user, name: automationName, prompt: automationPrompt, event_type: automationType, event_version: automationVersion, filters: JSON.parse(filters), enabled: true }); setNotice("Event automation created."); setAutomationName(""); setAutomationPrompt(""); setFilters("{}"); await load(); } catch (cause) { setNotice(cause instanceof Error ? cause.message : "Automation save failed"); } };
  const eventAutomations = catalog?.automations.filter((item) => item.trigger_kind === "event") || [];
  return <section className="settings-panel">
    <h3>Automations</h3><p>Create an event automation in three steps: first, run a local worker that detects a fact—such as a doorbell press, geofence arrival, or low-temperature threshold—and register the event types it may publish. Next, register each event type with a version and JSON Schema describing its payload. Finally, create an event automation with a fixed prompt and optional exact payload filters. When the worker publishes a valid matching event, Alphonse queues that prompt with the event details attached. Scheduled tasks use the same catalog, but are triggered by time rather than an external event.</p>
    <h4>Workers</h4><div className="form-field"><label>Worker ID</label><input value={workerId} onChange={(event) => setWorkerId(event.target.value)} placeholder="plant-monitor" /></div><div className="form-field"><label>Display name</label><input value={workerName} onChange={(event) => setWorkerName(event.target.value)} /></div><div className="form-field"><label>Allowed event types</label><input value={workerTypes} onChange={(event) => setWorkerTypes(event.target.value)} placeholder="plant.soil_humidity, doorbell.rang" /></div><button onClick={() => void saveWorker()}>Register worker</button>
    <h4>Event types</h4><div className="form-field"><label>Event type</label><input value={eventType} onChange={(event) => setEventType(event.target.value)} placeholder="plant.soil_humidity" /></div><div className="form-field"><label>Version</label><input value={eventVersion} onChange={(event) => setEventVersion(event.target.value)} /></div><div className="form-field"><label>JSON Schema</label><textarea value={schema} rows={5} onChange={(event) => setSchema(event.target.value)} /></div><div className="form-field"><label>History limit</label><input type="number" value={maxHistory} onChange={(event) => setMaxHistory(event.target.value)} /></div><button onClick={() => void saveEventType()}>Register event type</button>
    <h4>Event automation</h4><div className="form-field"><label>Name</label><input value={automationName} onChange={(event) => setAutomationName(event.target.value)} /></div><div className="form-field"><label>Fixed prompt</label><textarea value={automationPrompt} rows={3} onChange={(event) => setAutomationPrompt(event.target.value)} /></div><div className="form-field"><label>Event type</label><input value={automationType} onChange={(event) => setAutomationType(event.target.value)} placeholder="plant.soil_humidity" /></div><div className="form-field"><label>Version</label><input value={automationVersion} onChange={(event) => setAutomationVersion(event.target.value)} /></div><div className="form-field"><label>Exact payload filters (JSON object)</label><textarea value={filters} rows={3} onChange={(event) => setFilters(event.target.value)} /></div><button onClick={() => void saveAutomation()}>Create event automation</button>
    <h4>Registered event automations ({eventAutomations.length})</h4>{catalog && <><div className="automation-table-wrap"><table className="automation-table"><thead><tr><th scope="col">Name</th><th scope="col">Trigger event</th><th scope="col">Filters</th><th scope="col">Status</th></tr></thead><tbody>{eventAutomations.map((item) => <tr key={item.automation_id}><td>{item.name}</td><td><code>{item.trigger.event_type}@{item.trigger.event_version}</code></td><td>{Object.keys(item.trigger.filters || {}).length > 0 ? "Exact payload filters" : "None"}</td><td>{item.status}</td></tr>)}{eventAutomations.length === 0 && <tr><td colSpan={4}>No event automations registered.</td></tr>}</tbody></table></div><h4>Recent events</h4>{catalog.events.map((item) => <p key={`${item.event_type}:${item.source_event_id}`}>{item.event_type}@{item.event_version} · {item.source_event_id} · {item.dispatch_count} automation(s)</p>)}</>}<p>{notice}</p>
  </section>;
}

function SystemOneSettingsSection({ user }: { user: string }) {
  const [settings, setSettings] = useState<SystemOneSettings | null>(null);
  const [apiKey, setApiKey] = useState("");
  const [notice, setNotice] = useState("");
  const [saving, setSaving] = useState(false);
  useEffect(() => {
    void daemonRequest<{ settings: SystemOneSettings }>("system_one_settings", { actor_user_id: user })
      .then((result) => setSettings(result.settings))
      .catch((cause: unknown) => setNotice(errorNotice(cause, "System One settings unavailable")));
  }, [user]);
  const save = async () => {
    if (!settings) return;
    setSaving(true);
    setNotice(settings.enabled ? "Validating Jev connection…" : "Saving…");
    try {
      const result = await daemonRequest<{ settings: SystemOneSettings }>("save_system_one_settings", {
        actor_user_id: user,
        values: { ...settings, api_key: apiKey },
      });
      setSettings(result.settings);
      setApiKey("");
      setNotice(result.settings.enabled ? "Validated and saved." : "Saved. System One is disabled.");
    } catch (cause) {
      setNotice(errorNotice(cause, "System One validation failed"));
    } finally {
      setSaving(false);
    }
  };
  const status = settings?.validation_error || (settings?.validated_at
    ? `Last validated ${new Date(settings.validated_at).toLocaleString()}.`
    : "Not validated.");
  return <section className="settings-panel">
    <h3>System One</h3>
    <p>Configure TypeSafe.ai Jev for supported bounded decisions. The current conversation loop does not yet use these settings for tool selection or task decisions. Existing settings are preserved.</p>
    {settings && <>
      <div className="form-field checkbox-field"><label htmlFor="system-one-enabled"><input id="system-one-enabled" type="checkbox" checked={settings.enabled} onChange={(event) => setSettings({ ...settings, enabled: event.target.checked })} /> Enable System One</label></div>
      <div className="form-field"><label htmlFor="system-one-url">API URL</label><input id="system-one-url" value={settings.api_url} onChange={(event) => setSettings({ ...settings, api_url: event.target.value })} /></div>
      <div className="form-field"><label htmlFor="system-one-model">Model</label><input id="system-one-model" value={settings.model} onChange={(event) => setSettings({ ...settings, model: event.target.value })} /></div>
      <div className="form-field"><label htmlFor="system-one-key">API key</label><input id="system-one-key" type="password" value={apiKey} onChange={(event) => setApiKey(event.target.value)} placeholder={settings.has_api_key ? "Leave blank to keep the saved key" : "Enter TypeSafe.ai API key"} autoComplete="new-password" /></div>
      <details><summary>Decision thresholds</summary>
        <div className="form-field"><label htmlFor="system-one-yes">Evidence yes threshold</label><input id="system-one-yes" type="number" min="0" max="1" step="0.01" value={settings.yes_threshold} onChange={(event) => setSettings({ ...settings, yes_threshold: Number(event.target.value) })} /></div>
        <div className="form-field"><label htmlFor="system-one-no">Evidence no threshold</label><input id="system-one-no" type="number" min="0" max="1" step="0.01" value={settings.no_threshold} onChange={(event) => setSettings({ ...settings, no_threshold: Number(event.target.value) })} /></div>
      </details>
      <p><small>Supported decisions may send relevant context to the configured TypeSafe.ai endpoint. The API key stays in local settings and is never returned to the desktop.</small></p>
      <button disabled={saving || (settings.enabled && !settings.has_api_key && !apiKey)} onClick={() => void save()}>{settings.enabled ? "Validate & save" : "Save disabled settings"}</button>
      <p role="status">{notice || status}</p>
    </>}
    {!settings && notice && <p role="status">{notice}</p>}
  </section>;
}

function errorNotice(cause: unknown, fallback: string): string {
  if (cause instanceof Error && cause.message.trim()) return cause.message;
  if (typeof cause === "string" && cause.trim()) return cause.trim();
  if (cause && typeof cause === "object" && "message" in cause) {
    const message = (cause as { message?: unknown }).message;
    if (typeof message === "string" && message.trim()) return message.trim();
  }
  return fallback;
}
