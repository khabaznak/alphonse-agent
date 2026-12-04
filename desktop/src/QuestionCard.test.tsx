// @vitest-environment jsdom
import React, { act } from "react";
import { createRoot } from "react-dom/client";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi, beforeEach } from "vitest";
import { QuestionCard, submitQuestionAnswer } from "./QuestionCard";
import { daemonRequest } from "./api";
import type { Question } from "./types";
vi.mock("./api", () => ({ daemonRequest: vi.fn() }));
(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
const question: Question = { question_id: "q", task_id: "t", project_id: "", kind: "open_text", message: "What next?", choices: [] };
beforeEach(() => vi.clearAllMocks());
describe("question submission", () => {
  it("binds input to the question and actor and accepts only a confirmed matching answer", async () => {
    vi.mocked(daemonRequest).mockResolvedValue({ handled: true, question_id: "q", task_id: "t", answer: { text: "Next" } });
    await submitQuestionAnswer(question, "respondent", { text: "Next" });
    expect(daemonRequest).toHaveBeenCalledWith("answer_question", { user: "respondent", question_id: "q", payload: { text: "Next" } });
  });
  it.each([{handled:false}, {handled:true, invalid:true, message:"Invalid input"}, {handled:true, question_id:"other", task_id:"t", answer:{text:"Wrong"}}, {handled:true, question_id:"q", task_id:"other", answer:{text:"Wrong"}}])("rejects unavailable, invalid and misrouted answers", async (result) => {
    vi.mocked(daemonRequest).mockResolvedValue(result);
    await expect(submitQuestionAnswer(question,"respondent",{text:"Next"})).rejects.toThrow();
  });
  it("propagates transport failure for a visible retry", async () => {
    vi.mocked(daemonRequest).mockRejectedValue(new Error("Disconnected"));
    await expect(submitQuestionAnswer(question,"respondent",{text:"Next"})).rejects.toThrow("Disconnected");
  });
});
describe("recognizable schema-driven questions", () => {
  const render = (overrides: Partial<Question>) => renderToStaticMarkup(<QuestionCard question={{...question,...overrides}} user="respondent" timezone="America/Mexico_City" onDone={async()=>{}} />);
  it("labels text input and shows only the authorized context projection", () => {
    const html=render({context:{text:"Review fixture",artifacts:[{name:"Fixture",description:"Read-only context",status:"ready"},{status:"unavailable"}]}});
    expect(html).toContain("Alphonse needs your input");
    expect(html).toContain("Your answer");
    expect(html).toContain("Review fixture");
    expect(html).toContain("Related resource unavailable or no longer authorized.");
    expect(html).toContain("disabled");
  });
  it("renders unselected choices with a separate send action", () => {
    const yesNo = render({kind:"yes_no"});
    expect(yesNo).toContain('type="radio"');
    expect(yesNo).toContain(">No</span>");
    expect(yesNo).toContain(">Yes</span>");
    expect(yesNo).not.toContain("checked=");
    expect(yesNo).toContain('type="submit" disabled="">Send answer</button>');
    const choices=[{id:"a",label:"Alpha"},{id:"b",label:"Beta"}];
    expect(render({kind:"single_choice",choices})).toContain(">Alpha</span>");
    expect(render({kind:"multi_choice",choices})).toContain('type="checkbox"');
    expect(render({kind:"datetime"})).toContain("America/Mexico_City");
  });
  it("disables expired questions and offers refresh", () => {
    const html=render({expires_at:"2000-01-01T00:00:00Z"});
    expect(html).toContain("This question has expired.");
    expect(html).toContain("Check question status");
    expect(html).toContain('<fieldset disabled=""');
  });
});

describe("question card actions", () => {
  async function mountChoice() {
    const element = document.createElement("div");
    document.body.append(element);
    const root = createRoot(element);
    await act(async () => root.render(<QuestionCard question={{
      ...question, kind: "single_choice", choices: [{ id: "street", label: "Use street parking" }],
    }} user="respondent" timezone="UTC" onDone={async () => {}} />));
    const button = (label: string) => [...element.querySelectorAll("button")].find(item => item.textContent?.trim() === label)!;
    return { element, button, close: async () => { await act(async () => root.unmount()); element.remove(); } };
  }

  it("stages a selection and sends it only after pressing Send answer", async () => {
    vi.mocked(daemonRequest).mockResolvedValue({ handled: true, question_id: "q", task_id: "t", answer: { choice_id: "street" } });
    const card = await mountChoice();
    try {
      expect(card.button("Send answer").disabled).toBe(true);
      const option = card.element.querySelector<HTMLInputElement>('input[type="radio"]')!;
      await act(async () => option.click());
      expect(daemonRequest).not.toHaveBeenCalled();
      const enter = new KeyboardEvent("keydown", { key: "Enter", bubbles: true, cancelable: true });
      await act(async () => { option.dispatchEvent(enter); });
      expect(enter.defaultPrevented).toBe(true);
      expect(daemonRequest).not.toHaveBeenCalled();
      await act(async () => card.button("Send answer").click());
      expect(daemonRequest).toHaveBeenCalledExactlyOnceWith("answer_question", { user: "respondent", question_id: "q", payload: { choice_id: "street" } });
      expect(card.element.querySelector('[role="status"]')?.textContent).toBe("Answer received.");
    } finally {
      await card.close();
    }
  });

  it("defaults to keeping the question and requires explicit cancellation", async () => {
    vi.mocked(daemonRequest).mockResolvedValue({ cancelled: true });
    const card = await mountChoice();
    try {
      await act(async () => card.button("Cancel question").click());
      expect(document.activeElement).toBe(card.button("Keep question"));
      expect(daemonRequest).not.toHaveBeenCalled();
      await act(async () => card.button("Keep question").click());
      expect(daemonRequest).not.toHaveBeenCalled();
      await act(async () => card.button("Cancel question").click());
      await act(async () => card.button("Cancel question").click());
      expect(daemonRequest).toHaveBeenCalledExactlyOnceWith("cancel_question", { user: "respondent", question_id: "q" });
    } finally {
      await card.close();
    }
  });
});
