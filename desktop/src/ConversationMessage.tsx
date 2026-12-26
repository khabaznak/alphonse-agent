import { ConversationImages } from "./ConversationImages";
import { ReadAloud } from "./ReadAloud";
import { memo, useRef } from "react";
import ReactMarkdown, { type Components } from "react-markdown";
import { FileText } from "lucide-react";
import remarkGfm from "remark-gfm";
import { PrivateProviderResult } from "./a2ui";
import { formatMessageTime } from "./messageTime";
import type { ChatMessage, OutlookInboxResult } from "./types";

// Stable plugin identity and memoization matter for long histories in WebKit.
const REMARK_PLUGINS = [remarkGfm];
// File links remain ordinary links with the same Markdown URL safety policy.
// Do not infer execution capabilities or artifact permissions from a URL.
const MARKDOWN_COMPONENTS: Components = {
  a: ({ node: _node, href, children, ...props }) => {
    const file = /\.(?:pdf|docx?|xlsx?|csv|tsv|pptx?|zip|txt|md|json|html?)(?:[?#]|$)/i.test(href || "");
    return <a {...props} href={href} className={file ? "message-resource" : undefined}>{file && <FileText aria-hidden="true" size={16} />}{children}</a>;
  },
};
function sourceLabel(source: string): string {
  return source.replace(/[-_]/g, " ").replace(/\b\w/g, (character) => character.toUpperCase());
}

// Preserve the original clock notes in history and on demand. Only collapse
// the exact terminal timestamp format, never additional prose or a quotation.
const CLOCK_NOTE = /^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?[+-]\d\d:\d\d \([A-Za-z0-9_+./-]+; UTC \d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?\+00:00\)$/;
function AssistantText({ content, markdown, canRead, language }: { language?: string; content: string; markdown: boolean; canRead: boolean }) {
  const rendered = useRef<HTMLDivElement>(null);
  const systemTime = "\n\nHora del sistema al consultar el reloj: ";
  const prefix = content.lastIndexOf(systemTime) > content.lastIndexOf("\n\nHost clock observed as of: ")
    ? systemTime : "\n\nHost clock observed as of: ";
  const spanish = language?.split("-")[0] === "es" || prefix === systemTime;
  const index = content.lastIndexOf(prefix);
  const notes = index > 0 ? content.slice(index + prefix.length).split(/; (?=\d)/) : [];
  const collapse = notes.length > 0 && notes.every(note => CLOCK_NOTE.test(note));
  const body = collapse ? content.slice(0, index) : content;
  return <>
    {markdown ? <div className="message-markdown" ref={rendered}><ReactMarkdown remarkPlugins={REMARK_PLUGINS} components={MARKDOWN_COMPONENTS}>{body}</ReactMarkdown></div> : body}
    {canRead && body.trim() && <ReadAloud language={language} text={body} rendered={rendered} />}
    {collapse && <details className="message-clock"><summary>{spanish ? "Detalles del reloj" : "Clock details"}</summary>
      {spanish ? systemTime.trimStart() + notes.join("; ") : content.slice(index + 2)}</details>}
  </>;
}

function OutlookInboxCount({ result }: { result: OutlookInboxResult }) {
  const count = new Intl.NumberFormat(result.locale).format(result.count);
  const checkedAt = new Intl.DateTimeFormat(result.locale, {
    timeZone: result.timezone, year: "numeric", month: "short", day: "numeric",
    hour: "numeric", minute: "2-digit", timeZoneName: "short",
  }).format(new Date(result.observed_at));
  return <section className="outlook-inbox-result" aria-label="Outlook / Hotmail Inbox result">
    <p className="outlook-inbox-source">Outlook / Hotmail · Inbox</p>
    <dl><dt>Unread messages</dt><dd><bdi lang={result.locale}>{count}</bdi></dd></dl>
    <p>Checked <time dateTime={result.observed_at} lang={result.locale} dir="auto">{checkedAt}</time></p>
    {result.independent_findings?.gmail && (result.independent_findings.gmail.status === "complete"
      ? <p>Gmail Inbox has {new Intl.NumberFormat(result.locale).format(result.independent_findings.gmail.count)} unread {result.independent_findings.gmail.unit}.</p>
      : <p>The Gmail Inbox unread count could not be verified.</p>)}
    {result.independent_findings?.settings && (result.independent_findings.settings.status === "complete"
      ? (result.independent_findings.settings.integrations.length
        ? <p>Enabled integrations in Settings: {result.independent_findings.settings.integrations
          .map(({ provider, count }) => `${provider} (${count})`).join(", ")}.</p>
        : <p>No integrations were enabled in Settings.</p>)
      : <p>Enabled integrations in Settings could not be verified.</p>)}
    {result.question && <p dir="auto">{result.question}</p>}
  </section>;
}

export function ConversationMessage({ message, timezone, projectName = "", renderMarkdown = true }: { message: ChatMessage; timezone: string; projectName?: string; renderMarkdown?: boolean }) {
  const spanish = message.reply_language?.split("-")[0] === "es";
  const timestamp = message.created_at ? formatMessageTime(message.created_at, timezone) : null;
  return <article className={`message ${message.role} conversation-message`} data-conversation-message-id={message.id} aria-label={message.role === "assistant" ? "Alphonse" : message.role === "user" ? "You" : "System notice"}>
    {message.source && !["desktop", "ledger"].includes(message.source) && <small className="message-source" title={`Sent from ${message.source}`}>↗ {sourceLabel(message.source)}</small>}
    {message.project_id && <small className="message-project-association" title="Task project context">Project · {projectName || message.project_id}</small>}
    {message.role === "assistant" && message.private_reply_owner && message.private_outlook_inbox?.status === "complete"
      ? <>{message.private_card_companion && <p dir="auto">{message.private_card_companion}</p>}
        <OutlookInboxCount result={message.private_outlook_inbox.result} /></>
      : message.role === "assistant" && message.private_reply_owner && message.private_reply_surface
        ? <>{message.private_card_companion && <p dir="auto">{message.private_card_companion}</p>}
          <PrivateProviderResult key={message.private_reply_surface.surfaceId} surface={message.private_reply_surface} /></>
      : message.role === "assistant" && !message.private_reply_plain_text
        ? <AssistantText language={message.reply_language} content={message.content} markdown={renderMarkdown}
          canRead={message.id.startsWith("owner:") && !message.private_reply_owner && !message.committed_effect} />
        : message.role === "user" && message.imageHistory
          ? <ConversationImages history={message.imageHistory} content={message.content} />
          : message.content}
    {message.committed_effect?.kind === "scheduled_task_cancelled" && <aside aria-label={spanish ? "Cancelación verificada" : "Verified cancellation"}>
      {spanish ? "Tarea programada cancelada" : "Scheduled task cancelled"}: {message.committed_effect.name}.
      {message.committed_effect.execution_may_have_started && (spanish
        ? " Es posible que la tarea ya haya comenzado." : " The task may already have started.")}
    </aside>}
    {timestamp && <time className="message-timestamp" dateTime={message.created_at} title={timestamp.tooltip}>{timestamp.visible}</time>}
  </article>;
}

export const MemoizedConversationMessage = memo(ConversationMessage);

