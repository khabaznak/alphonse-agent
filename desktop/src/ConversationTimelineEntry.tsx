import { IntegrationDiagnosticCard } from "./IntegrationDiagnosticCard";
import type { DiagnosticAction, IntegrationDiagnostic } from "./integrationDiagnostic";
import { useState, type ReactNode } from "react";
import { ConversationActivity } from "./ConversationActivity";
import { ConversationPartialReport, ConversationRecallCoverage } from "./ConversationPartialReport";
import { ConversationFailure, ConversationFailureRecovery, ConversationReadbackStatus, ConversationScheduleFailure, ConversationUnconfirmedAction } from "./ConversationFailure";
import { ConversationWorkLog, focusRequestWorkLog } from "./ConversationWorkLog";
import { ConversationTimelineMessage } from "./ConversationTimelineMessage";
import { decodeFailureRecovery, decodePartialReport, decodeScheduleNotice, type ConversationFailureRecord } from "./conversationFailures";
import { ownerFailureMessage, separateConversationCopy, type OwnerRequest } from "./ownerConversation";
import { formatOwnerDeferralTime, ownerDeferralCopy, type OwnerDeferral } from "./ownerRecovery";
import type { ChatMessage, McpSetupDraft, Question } from "./types";
import type { McpServer } from "./McpIntegrations";
import type { OwnerQuestion } from "./ownerQuestions";
import { isDesktopConversationRequest, type WorkLogPlacement } from "./conversationTimeline";
import "./mcpConversation.css";

const OUTLOOK_RECOVERY = new Set([
  "inbox_access_required", "account_ambiguous", "paused", "refresh_required", "reconnect_required", "provider_denied",
]);

/** Keep a locally observed failure directly after the matching conversation message. */
export function ConversationTimelineEntry({ message, questions, user, timezone, onDone, projectName, memoize, renderMarkdown, failures, onFailureDismissedChange, workLogRequest, workLogHistoryRevision, workLogPlacement, requestStatus, active, activityStartedAt, onReviewRecovery, onOpenModelSettings, onOpenOutlookSettings, onOpenGmailSettings, onOpenMcpSetup, mcpConnectionStatus, onManageMcp, onDraftQuestion, showFailureRecovery, showPartialReport, checkingAction, waitingForSource, parkedWork, availableOwnerQuestions, onReplyToScheduleQuestion, onReviewSchedules, diagnosticPending, diagnosticUnavailable, onDiagnosticAction, onCancelDiagnostic }: {
  message: ChatMessage; questions: Question[]; user: string; timezone: string; onDone: () => Promise<void>;
  projectName: string; memoize: boolean; renderMarkdown: boolean; failures: ConversationFailureRecord[];
  onFailureDismissedChange: (messageId: string, dismissed: boolean) => void;
  showFailureRecovery?: boolean;
  requestStatus?: ReactNode;
  showPartialReport?: boolean;
  checkingAction?: boolean;
  waitingForSource?: boolean;
  parkedWork?: OwnerDeferral;
  availableOwnerQuestions?: OwnerQuestion[];
  onReplyToScheduleQuestion?: (messageId: string) => void;
  onReviewSchedules?: () => void;
  workLogRequest?: OwnerRequest; workLogHistoryRevision?: number; active?: boolean; activityStartedAt?: number; onReviewRecovery?: (messageId: string) => void; onOpenModelSettings?: () => void; onDraftQuestion?: (messageId: string, content: string, createdAt?: string) => void;
  workLogPlacement?: WorkLogPlacement;
  onOpenOutlookSettings?: () => void;
  diagnosticPending?: boolean;
  diagnosticUnavailable?: boolean;
  onDiagnosticAction?: (diagnostic: IntegrationDiagnostic, action: DiagnosticAction) => void;
  onCancelDiagnostic?: (action: DiagnosticAction) => void;
  onOpenGmailSettings?: () => void;
  onOpenMcpSetup?: (draft: McpSetupDraft) => void;
  mcpConnectionStatus?: McpServer["status"];
  onManageMcp?: () => void;
}) {
  const failure = failures.find((entry) => entry.messageId === message.id && entry.failureCode !== "cancelled"
    && (!active || entry.failureCode !== "action_unconfirmed"));
  const isDesktopRequest = isDesktopConversationRequest(message);
  const partial = showPartialReport && isDesktopRequest ? decodePartialReport(message.failure_recovery) : undefined;
  const recovery = showFailureRecovery && isDesktopRequest ? decodeFailureRecovery(message.failure_recovery) ?? failure?.recovery : undefined;
  const scheduleNotice = showFailureRecovery && !active && isDesktopRequest && message.source === "desktop"
    ? decodeScheduleNotice(message.failure_code, message.schedule_failure, message.schedule_reply_to) : undefined;
  const scheduleReply = scheduleNotice?.replyTo;
  const canReplyWithTime = scheduleReply && availableOwnerQuestions?.some((question) => question.message_id === scheduleReply);
  const mcpDraft = message.role === "assistant" && message.private_reply_owner === user
    ? message.private_mcp_setup_draft : undefined;
  const mcpStatus = mcpDraft && mcpConnectionStatus;
  const display = mcpStatus ? { ...message, content: mcpSetupStatus[mcpStatus] } : message;
  const messageView = <ConversationTimelineMessage message={display} questions={questions} user={user} timezone={timezone} onDone={onDone} projectName={projectName} memoize={memoize} renderMarkdown={renderMarkdown} />;
  const failureCode = message.failure_code ?? failure?.failureCode;
  const requestWithWorkLog = workLogPlacement?.kind === "reply" ? workLogPlacement.request
    : isDesktopRequest && workLogPlacement?.kind !== "after-reply" ? message : undefined;
  const showWorkLog = requestWithWorkLog && workLogRequest
    && (partial || !recovery || (failureCode && failureCode !== "source_unavailable"));
  const workLog = showWorkLog && <ConversationWorkLog request={workLogRequest} messageId={requestWithWorkLog.id} historyRevision={workLogHistoryRevision} active={Boolean(active)} timezone={timezone} revealFailure={failure?.failureCode === "model_response_invalid" && !failure.dismissed} actionRecovery={showFailureRecovery ? requestWithWorkLog.action_recovery : undefined} disclosureId={`conversation-work-log-${requestWithWorkLog.id}`}>
    {partial && <ConversationRecallCoverage report={partial} />}
  </ConversationWorkLog>;
  const activity = (active || workLog) && <div className={`conversation-request-work${active ? " is-active" : ""}`}>
    {active && <ConversationActivity startedAt={activityStartedAt} />}
    {workLog}
  </div>;
  if (partial) return <>{messageView}<ConversationPartialReport report={partial} onOpenIntegrations={onManageMcp} onOpenGmail={onOpenGmailSettings} recoveryButtonId={"partial-report-recovery-" + message.id} />{activity}{requestStatus}</>;
  if (recovery) {
    return <>{messageView}<ConversationFailureRecovery recovery={recovery} failureCode={failureCode} />{activity}{requestStatus}</>;
  }
  if (showFailureRecovery && isDesktopRequest && message.source === "desktop" && checkingAction) {
    return <>{messageView}<ConversationReadbackStatus recoveryTriggerId={`owner-recovery-trigger-${message.id}`}
      onReviewRecovery={onReviewRecovery ? () => onReviewRecovery(message.id) : undefined} />{activity}{requestStatus}</>;
  }
  if (showFailureRecovery && isDesktopRequest && message.source === "desktop" && !active
      && message.failure_code === "action_unconfirmed") {
    return <>{messageView}<ConversationUnconfirmedAction recoveryTriggerId={`owner-recovery-trigger-${message.id}`}
      onReviewRecovery={onReviewRecovery ? () => onReviewRecovery(message.id) : undefined} />{activity}{requestStatus}</>;
  }
  if (showFailureRecovery && isDesktopRequest && !active && message.failure_code === "cancelled") {
    const spanish = navigator.language?.split("-")[0].toLowerCase() === "es";
    return <>{messageView}
      <div className="conversation-readback-status" role="status" lang={spanish ? "es" : "en"}>
        <strong>{spanish ? "Solicitud cancelada" : "Request cancelled"}</strong>
      </div>
      {activity}{requestStatus}</>;
  }
  if (scheduleNotice) return <>{messageView}<ConversationScheduleFailure reason={scheduleNotice.reason}
    onReplyWithTime={canReplyWithTime && onReplyToScheduleQuestion ? () => onReplyToScheduleQuestion(scheduleReply) : undefined}
    onReviewSchedules={scheduleNotice.reason === "reply_question_consumed" ? onReviewSchedules : undefined}
    onViewWorkLog={workLogRequest ? () => focusRequestWorkLog(message.id) : undefined} />{activity}{requestStatus}</>;
  return <>
    {messageView}
    {showPartialReport && message.role === "assistant" && message.private_reply_owner === user && message.integration_diagnostic
      && <IntegrationDiagnosticCard diagnostic={message.integration_diagnostic} messageId={message.id}
        timezone={timezone} pending={diagnosticPending} unavailable={diagnosticUnavailable}
        onAction={onDiagnosticAction} onCancel={onCancelDiagnostic} />}
    {mcpStatus && onManageMcp && <div className="mcp-conversation-actions">
      <button type="button" onClick={onManageMcp}>Manage integrations</button>
    </div>}
    {mcpDraft && !mcpStatus && onOpenMcpSetup
      && <McpConnectionDraft messageId={message.id} draft={mcpDraft} onReview={onOpenMcpSetup} />}
    {onOpenOutlookSettings && message.role === "assistant" && message.private_reply_owner === user
      && message.private_outlook_inbox && OUTLOOK_RECOVERY.has(message.private_outlook_inbox.status)
      && <button type="button" className="outlook-conversation-settings" onClick={onOpenOutlookSettings}>Open Outlook / Hotmail settings</button>}
    {failure && <ConversationFailure recoveryTriggerId={`owner-recovery-trigger-${message.id}`} message={ownerFailureMessage(failure.failureCode)} dismissed={failure.dismissed} onDismissedChange={(dismissed) => onFailureDismissedChange(failure.messageId, dismissed)} onReviewRecovery={onReviewRecovery ? () => onReviewRecovery(failure.messageId) : undefined} onViewWorkLog={workLogRequest && isDesktopRequest ? () => focusRequestWorkLog(message.id) : undefined} onDraftQuestion={onDraftQuestion && message.role === "user" ? () => onDraftQuestion(message.id, message.content, message.created_at) : undefined} hasWorkLog={Boolean(workLogRequest && isDesktopRequest)} onOpenModelSettings={onOpenModelSettings && ["media_unavailable", "model_not_configured", "model_cli_missing", "model_auth_unverified", "model_auth_required", "model_cli_upgrade_required"].includes(failure.failureCode) ? onOpenModelSettings : undefined} />}
    {parkedWork && isDesktopRequest && !failure && <ConversationParkedWork work={parkedWork} timezone={timezone}
      recoveryTriggerId={`owner-recovery-trigger-${message.id}`}
      onReviewRecovery={onReviewRecovery ? () => onReviewRecovery(message.id) : undefined} />}
    {waitingForSource && isDesktopRequest && !failure && workLogRequest
      && <ConversationSourceWait key={message.id} request={workLogRequest} messageId={message.id} />}
    {activity}
    {requestStatus}
  </>;
}

function ConversationParkedWork({ work, timezone, recoveryTriggerId, onReviewRecovery }: {
  work: OwnerDeferral; timezone: string; recoveryTriggerId: string; onReviewRecovery?: () => void;
}) {
  const copy = ownerDeferralCopy();
  const wake = formatOwnerDeferralTime(work.resume_at, timezone, copy.language);
  return <section className="conversation-readback-status" aria-label={copy.title} lang={copy.language}>
    <div role="status">
      <strong>{copy.title}</strong> <time dateTime={work.resume_at}>{wake}</time>
      <p>{copy.condition} <span dir="auto">{work.condition}</span></p>
    </div>
    {onReviewRecovery && <button type="button" id={recoveryTriggerId} onClick={onReviewRecovery}>
      {work.can_abandon ? copy.review : copy.reviewOnly}
    </button>}
  </section>;
}

function ConversationSourceWait({ request, messageId }: { request: OwnerRequest; messageId: string }) {
  const copy = separateConversationCopy();
  const [stop, setStop] = useState<"idle" | "pending" | "requested" | "finished" | "unconfirmed">("idle");

  async function requestStop() {
    setStop("pending");
    try {
      const result = await request<{ status: string; active_task?: { message_id?: string } }>(
        "experimental_owner_stop_conversation", { message_id: messageId },
      );
      if (result.status === "cancel_requested" && result.active_task?.message_id === messageId) setStop("requested");
      else if (result.status === "no_active_task") setStop("finished");
      else setStop("unconfirmed");
    } catch {
      setStop("unconfirmed");
    }
  }

  const notice = { idle: copy.waiting, pending: copy.stopping, requested: copy.stopped,
    finished: copy.finished, unconfirmed: copy.stopUnconfirmed }[stop];
  return <section className="conversation-readback-status" aria-label={copy.waiting} lang={copy.language}>
    <p role="status">{notice}</p>
    {stop !== "requested" && stop !== "finished"
      && <button type="button" disabled={stop === "pending"} onClick={() => void requestStop()}>{copy.stop}</button>}
  </section>;
}

const mcpSetupStatus: Record<McpServer["status"], string> = {
  connected: "The server was added with the tool access you selected.",
  paused: "The server is paused. You can resume it in Integrations.",
  reconnect_required: "The server needs to be reconnected in Integrations.",
};

function McpConnectionDraft({ messageId, draft, onReview }: { messageId: string; draft: McpSetupDraft; onReview: (draft: McpSetupDraft) => void }) {
  return <article className="card mcp-conversation-draft">
    <h2>{draft.display_name}</h2>
    <p><code>{draft.endpoint}</code></p>
    <small>Draft · Pending admin review</small>
    <div><button type="button" id={`mcp-setup-review-${messageId}`} onClick={() => onReview(draft)}>Review in Integrations</button></div>
  </article>;
}
