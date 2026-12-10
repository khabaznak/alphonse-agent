import type { ReactNode, RefObject } from "react";
import { alternateSendMode, conversationSendLabel, primarySendMode, shouldSendOnKey, type ConversationSendMode } from "./conversationSendMode";
import { ownerActionLimitCopy, parseOwnerActionLimit, separateConversationCopy } from "./ownerConversation";
import { ArrowUp, Plus } from "lucide-react";

type Props = {
  prompt: string; task?: string; mode: ConversationSendMode; enterToSend: boolean; reviewDraft: boolean;
  killSwitchRequested?: boolean;
  textareaRef: RefObject<HTMLTextAreaElement | null>; commandMenuRef: RefObject<HTMLDetailsElement | null>;
  canSendSeparateRequest?: boolean;
  waitingTask?: boolean;
  actionLimit?: { value: string; onChange: (value: string) => void };
  suggestions: readonly string[]; commands: readonly string[]; context: ReactNode; suggestion: ReactNode;
  onChange: (value: string) => void; onSend: (mode: ConversationSendMode | "normal" | "separate", task?: string) => void;
  onReview: () => void;
};
export function ConversationComposer(props: Props) {
  const { prompt, task, mode, enterToSend, reviewDraft, killSwitchRequested, textareaRef, commandMenuRef, suggestions, commands, context, suggestion, onChange, onSend, onReview } = props;
  const separateCopy = separateConversationCopy();
  const limitCopy = ownerActionLimitCopy();
  const actionLimit = props.actionLimit;
  const parsedLimit = parseOwnerActionLimit(actionLimit?.value ?? "");
  const alternate = alternateSendMode(mode);
  const sendLabel = (sendMode: ConversationSendMode) => props.waitingTask
    ? separateCopy[sendMode] : conversationSendLabel(sendMode);
  const send = () => {
    if (killSwitchRequested) onSend("normal", task);
    else if (!reviewDraft) onSend(primarySendMode(task, mode), task);
  };
  return <>
    {reviewDraft && !killSwitchRequested && <div className="conversation-draft-review" role="status"><strong>The active task changed while you were writing.</strong> Your draft is still here. Review it and the current send action before continuing. <button type="button" onClick={onReview}>I’ve reviewed my message</button></div>}
    {!killSwitchRequested && suggestion}
    <form className="composer" onSubmit={event => { event.preventDefault(); send(); }} onKeyDown={event => { if (event.key === "Escape" && commandMenuRef.current?.open) { event.preventDefault(); event.stopPropagation(); commandMenuRef.current.open = false; textareaRef.current?.focus(); } }}>
      {suggestions.length > 0 && <div className="suggestions">{suggestions.map(item => <button type="button" key={item} onClick={() => onChange(item)}>{item}</button>)}</div>}
      <textarea ref={textareaRef} aria-label="Message Alphonse" value={prompt} onKeyDown={event => { if (!shouldSendOnKey(event.key, event.shiftKey, enterToSend)) return; event.preventDefault(); send(); }} onChange={event => onChange(event.target.value)} placeholder="Ask Alphonse, or hand something over…" rows={1} />
      <div className="composer-bottom"><details ref={commandMenuRef} className="composer-command-menu"><summary aria-label="Conversation commands" title="Conversation commands"><Plus aria-hidden="true" /></summary><div><p>{prompt.trim() ? "Keep or send your draft before choosing a command." : "Choose a command to prepare in the composer."}</p>{commands.map(command => <button key={command} type="button" disabled={Boolean(prompt.trim())} onClick={() => { onChange(command); if (commandMenuRef.current) commandMenuRef.current.open = false; textareaRef.current?.focus(); }}>{command}</button>)}</div></details><span className="composer-context">{context}</span>
        {!killSwitchRequested && actionLimit && <details className="composer-action-limit" lang={limitCopy.language}>
          <summary>{typeof parsedLimit === "number" ? `${limitCopy.label} · ${parsedLimit}` : limitCopy.label}</summary>
          <div>
            <label>
              {limitCopy.field}
              <input type="text" inputMode="numeric" value={actionLimit.value}
                aria-invalid={parsedLimit === null} aria-describedby="composer-action-limit-hint"
                onChange={event => actionLimit.onChange(event.target.value)} />
            </label>
            <p id="composer-action-limit-hint">{parsedLimit === null ? limitCopy.invalid : limitCopy.hint}</p>
          </div>
        </details>}
        {killSwitchRequested ? <button className="send conversation-send-active" type="submit">Cancel conversation task</button>
          : task ? <button className="send conversation-send-active" lang={props.waitingTask ? separateCopy.language : undefined} type="submit" disabled={reviewDraft}>{sendLabel(mode)}</button> : <button className="send" type="submit" disabled={reviewDraft} aria-label="Send" title="Send message"><ArrowUp aria-hidden="true" /></button>}</div>
    </form>
    {task && !killSwitchRequested && <div className="conversation-send-options">
      <button type="button" className="conversation-send-alternative" lang={props.waitingTask ? separateCopy.language : undefined} disabled={reviewDraft} onClick={() => onSend(alternate, task)}>{sendLabel(alternate)} →</button>
      {props.canSendSeparateRequest && <button type="button" className="conversation-send-alternative"
        lang={separateCopy.language} disabled={reviewDraft || !prompt.trim()}
        onClick={() => onSend("separate", task)}>{separateCopy.ask}</button>}
    </div>}
  </>;
}
