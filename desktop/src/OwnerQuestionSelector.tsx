import { questionPreview, type OwnerQuestion } from "./ownerQuestions";

type Props = {
  questions: OwnerQuestion[];
  selectedId: string;
  disabled: boolean;
  pendingQuestion?: { message: string; revision?: string };
  onSelect: (messageId: string) => void;
};

/** Selection is always explicit; a normal message never inherits a target. */
export function OwnerQuestionSelector({ questions, selectedId, disabled, pendingQuestion, onSelect }: Props) {
  if (!questions.length && !selectedId) return null;
  const selected = questions.find((question) => question.message_id === selectedId &&
    (!pendingQuestion || (question.waiting_for_reply === true && question.question === pendingQuestion.message
      && question.question_revision === pendingQuestion.revision)));
  return <section className="composer-hint" aria-label="Reply to a question">
    {selectedId && <div className="owner-question-selection">
      <p role="status">{selected ? `Replying to: ${selected.question}` : "This question changed or is no longer available."}</p>
      <button type="button" disabled={disabled} onClick={() => onSelect("")}>Cancel reply</button>
    </div>}
    {!selectedId && <details><summary>Reply to a previous question</summary>
      <p>Choose a question explicitly. Your reply starts a new request with that question as context.</p>
      {questions.map((question) => <p key={question.message_id}>
        <button type="button" disabled={disabled} aria-pressed={selectedId === question.message_id}
          onClick={() => onSelect(question.message_id)}>Reply to: {questionPreview(question.question)}</button>
      </p>)}
    </details>}
  </section>;
}
