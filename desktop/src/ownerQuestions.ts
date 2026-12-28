import type { OwnerRequest } from "./ownerConversation";

/** The daemon returns only confirmed questions visible to the current owner. */
export type OwnerQuestion = { message_id: string; question: string; waiting_for_reply?: boolean; question_revision?: string };

export function questionPreview(question: string, limit = 160): string {
  const text = question.trim().replace(/\s+/g, " ");
  const characters = Array.from(text);
  return characters.length > limit ? `${characters.slice(0, limit - 1).join("").trimEnd()}…` : text;
}

export async function listOwnerQuestions(request: OwnerRequest): Promise<OwnerQuestion[]> {
  const result = await request<{ questions: OwnerQuestion[] }>("experimental_owner_questions", {});
  return checkedOwnerQuestions(result);
}

export function checkedOwnerQuestions(value: unknown): OwnerQuestion[] {
  const result = value as { questions: OwnerQuestion[] };
  if (!result || !Array.isArray(result.questions) || result.questions.some((item) =>
    !item || !/^[0-9a-f]{32}$/.test(item.message_id) || typeof item.question !== "string" || !item.question.trim()
    || (item.waiting_for_reply !== undefined && typeof item.waiting_for_reply !== "boolean")
    || (item.question_revision !== undefined && (typeof item.question_revision !== "string" || !/^[0-9a-f]{64}$/.test(item.question_revision))))) {
    throw new Error("Your confirmed questions could not be checked.");
  }
  return result.questions;
}

export async function dismissOwnerQuestion(request: OwnerRequest, messageId: string): Promise<void> {
  const result = await request<{ message_id: string; status: string }>("experimental_owner_dismiss_question", { message_id: messageId });
  if (result?.message_id !== messageId || result.status !== "dismissed") {
    throw new Error("Alphonse could not confirm dismissal of this question.");
  }
}
