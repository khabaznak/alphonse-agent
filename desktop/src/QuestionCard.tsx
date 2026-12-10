import { useEffect, useId, useRef, useState } from "react";
import { CircleHelp } from "lucide-react";
import { daemonRequest } from "./api";
import type { Question } from "./types";
import { formatMessageTime } from "./messageTime";
import "./question-input-card.css";

type AnswerResult = { handled?: boolean; invalid?: boolean; ambiguous?: boolean; question_id?: string; task_id?: string; message?: string; answer?: Record<string, unknown> };

class QuestionAnswerRejected extends Error {}

export async function submitQuestionAnswer(question: Question, user: string, payload: Record<string, unknown>): Promise<void> {
  const result = await daemonRequest<AnswerResult>("answer_question", { user, question_id: question.question_id, payload });
  if (result.invalid || result.ambiguous || result.handled === false) {
    throw new QuestionAnswerRejected(result.message || "This question is no longer available. Refresh to check its status.");
  }
  if (!result.handled || result.question_id !== question.question_id || result.task_id !== question.task_id || !Object.keys(result.answer || {}).length) {
    throw new Error("Alphonse could not confirm the answer for this question.");
  }
}

export function QuestionCard({ question, user, timezone, projectName, onDone }: { question: Question; user: string; timezone: string; projectName?: string; onDone: () => Promise<void> }) {
  const id = useId();
  const [value, setValue] = useState("");
  const [selected, setSelected] = useState<string[]>([]);
  const [error, setError] = useState("");
  const [status, setStatus] = useState("");
  const [checking, setChecking] = useState(false);
  const [confirmingCancel, setConfirmingCancel] = useState(false);
  const busy = useRef(false);
  const cancelButton = useRef<HTMLButtonElement>(null);
  const keepButton = useRef<HTMLButtonElement>(null);
  const expired = Boolean(question.expires_at && Date.parse(question.expires_at) <= Date.now());
  const disabled = Boolean(status) || expired || checking;
  const multiple = question.kind === "multi_choice";
  const hasChoices = multiple || question.kind === "single_choice" || question.kind === "yes_no";
  const choices = question.kind === "yes_no" ? [{ id: "yes", label: "Yes" }, { id: "no", label: "No" }] : question.choices;
  const canSend = multiple ? selected.length > 0 : Boolean(value.trim());
  const timestamp = question.created_at ? formatMessageTime(question.created_at, timezone) : null;

  useEffect(() => {
    if (confirmingCancel) keepButton.current?.focus();
  }, [confirmingCancel]);

  const refresh = async () => {
    setChecking(true);
    try {
      await onDone();
      setError("");
    } catch {
      setError("The question’s status could not be refreshed. Try again.");
    } finally {
      setChecking(false);
    }
  };

  const act = async (payload?: Record<string, unknown>) => {
    if (busy.current || disabled) return;
    busy.current = true;
    setConfirmingCancel(false);
    setStatus(payload ? "Sending answer…" : "Cancelling question…");
    setError("");
    try {
      if (payload) await submitQuestionAnswer(question, user, payload);
      else {
        const result = await daemonRequest<{ cancelled: boolean }>("cancel_question", { user, question_id: question.question_id });
        if (!result.cancelled) throw new QuestionAnswerRejected("This question is no longer available. Refresh to check its status.");
      }
      setStatus(payload ? "Answer received." : "Question cancelled.");
      await refresh();
    } catch (cause) {
      setStatus("");
      setError(cause instanceof QuestionAnswerRejected ? cause.message :
        (payload ? "Could not confirm that your answer was received. You can check the question’s status before sending again."
          : "Could not confirm that the question was cancelled. You can check its status before trying again."));
    } finally {
      busy.current = false;
    }
  };

  const submit = () => {
    if (!canSend || confirmingCancel) return;
    switch (question.kind) {
      case "multi_choice": return act({ choice_ids: selected });
      case "single_choice": return act({ choice_id: value });
      case "yes_no": return act({ answer: value === "yes" });
      case "datetime": return act({ datetime: value });
      case "open_text": return act({ text: value.trim() });
    }
  };

  return <section className="question-card question-input-card" data-question-id={question.question_id} aria-label="Question from Alphonse"
    aria-describedby={`${id}-prompt`} tabIndex={-1}>
    <header className="question-input-meta">
      <span><CircleHelp size={14} aria-hidden="true" />{projectName || "Alphonse needs your input"}</span>
      {timestamp && <time className="message-timestamp" dateTime={question.created_at} title={timestamp.tooltip}>{timestamp.visible}</time>}
    </header>
    <h3 id={`${id}-prompt`} className="question-input-prompt">{question.message}</h3>
    {question.context?.text && <p className="question-context">{question.context.text}</p>}
    {question.context?.artifacts?.map((artifact, index) => <article className="question-resource" key={artifact.artifact_id || index}>
      {artifact.name ? <><strong>{artifact.name}</strong><p>{artifact.description}</p><small>{artifact.status === "ready" ? "Related skill resource · read-only context" : "Resource currently unavailable"}</small></> : <p>Related resource unavailable or no longer authorized.</p>}
    </article>)}
    <form onSubmit={event => { event.preventDefault(); void submit(); }}>
      <fieldset disabled={disabled || confirmingCancel} className="question-fields">
        <legend className={hasChoices ? "question-input-instruction" : "question-answer-legend"}>
          {multiple ? "Choose one or more" : hasChoices ? "Choose one" : "Your answer"}
        </legend>
        {hasChoices && <div className="question-input-options">
          {choices.map(choice => <label key={choice.id}>
            <input type={multiple ? "checkbox" : "radio"} name={`${id}-response`} value={choice.id}
              checked={multiple ? selected.includes(choice.id) : value === choice.id}
              onKeyDown={event => { if (event.key === "Enter") event.preventDefault(); }}
              onChange={event => {
                if (!multiple) setValue(choice.id);
                else {
                  const checked = event.target.checked;
                  setSelected(current => checked ? [...current, choice.id] : current.filter(item => item !== choice.id));
                }
              }} />
            <span>{choice.label}</span>
          </label>)}
        </div>}
        {question.kind === "datetime" && <label className="question-input-field">Date and time ({timezone})<input required type="datetime-local" value={value} onChange={event => setValue(event.target.value)} /></label>}
        {question.kind === "open_text" && <label className="question-input-field">Your answer<textarea required value={value} onChange={event => setValue(event.target.value)} rows={2} /></label>}
      </fieldset>
      {!expired && <div className="question-input-footer">
        <button type="submit" disabled={disabled || confirmingCancel || !canSend}>Send answer</button>
        {!confirmingCancel && <button type="button" className="question-input-quiet" ref={cancelButton} disabled={disabled}
          onClick={() => setConfirmingCancel(true)}>Cancel question</button>}
      </div>}
      {confirmingCancel && !expired && <section className="question-cancel-confirmation" aria-labelledby={`${id}-cancel-title`}>
        <strong id={`${id}-cancel-title`}>Cancel this question?</strong>
        <p>Alphonse will close this question without an answer.</p>
        <div className="question-input-footer">
          <button type="button" className="question-input-keep" ref={keepButton} onClick={() => {
            setConfirmingCancel(false);
            window.requestAnimationFrame(() => cancelButton.current?.focus());
          }}>Keep question</button>
          <button type="button" className="question-input-quiet" onClick={() => void act()}>Cancel question</button>
        </div>
      </section>}
    </form>
    {(status || expired) && <p className="question-input-status" role="status">{expired ? "This question has expired." : status}</p>}
    {error && <p className="question-input-error" role="alert">{error}</p>}
    {(error || expired || checking) && <button type="button" className="question-input-quiet" disabled={checking} onClick={() => void refresh()}>
      {checking ? "Checking…" : "Check question status"}
    </button>}
  </section>;
}
