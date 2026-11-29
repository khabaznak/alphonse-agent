import { describe, expect, it, vi } from "vitest";
import { DesktopPollCycle, pollForKnownUser, reuseQuestions, reuseQueueStatus, withoutTaskProgressSurfaces } from "./pollState";

describe("idle desktop poll state", () => {
  it("waits for the actual owner before making an authenticated poll", async () => {
    const poll = vi.fn(async () => ({ connected: true }));
    expect(await pollForKnownUser("", poll)).toBeNull();
    expect(await pollForKnownUser("  ", poll)).toBeNull();
    expect(poll).not.toHaveBeenCalled();
    expect(await pollForKnownUser("fixture-owner", poll)).toEqual({ connected: true });
    expect(poll).toHaveBeenCalledTimes(1);
  });

  it("shares interval work and runs one fresh manual cycle after the active cycle", async () => {
    const runner = new DesktopPollCycle();
    let finish!: () => void;
    const blocked = new Promise<void>(resolve => { finish = resolve; });
    const first = vi.fn(() => blocked);
    const interval = vi.fn(async () => {});
    const earlierManualRefresh = vi.fn(async () => {});
    const latestManualRefresh = vi.fn(async () => {});
    const active = runner.run(first);
    expect(runner.run(interval)).toBe(active);
    const queued = runner.run(earlierManualRefresh, true);
    expect(runner.run(latestManualRefresh, true)).toBe(queued);
    await Promise.resolve();
    expect(first).toHaveBeenCalledTimes(1);
    expect(latestManualRefresh).not.toHaveBeenCalled();
    finish();
    await queued;
    expect(interval).not.toHaveBeenCalled();
    expect(earlierManualRefresh).not.toHaveBeenCalled();
    expect(latestManualRefresh).toHaveBeenCalledTimes(1);
    await runner.run(interval);
    expect(interval).toHaveBeenCalledTimes(1);
  });
  it("preserves question identity when contents are unchanged", () => {
    const current = [{ question_id: "q1", task_id: "task-1", project_id: "p1", message: "Continue?", kind: "yes_no" as const, choices: [] }];
    expect(reuseQuestions(current, current.map((question) => ({ ...question })))).toBe(current);
    expect(reuseQuestions(current, [{ ...current[0], message: "Ready?" }])).not.toBe(current);
  });

  it("preserves queue identity when counts are unchanged", () => {
    const current = { ready: 0, processing: 0 };
    expect(reuseQueueStatus(current, { ready: 0, processing: 0 })).toBe(current);
    expect(reuseQueueStatus(current, { ready: 1, processing: 0 })).not.toBe(current);
  });

  it("clears stale task progress while retaining other surfaces after a daemon restart", () => {
    const question = { surfaceId: "question:q1", catalogId: "alphonse.desktop.catalog.v2", components: {}, dataModel: {} };
    const progress = { surfaceId: "task-progress:t1", catalogId: "alphonse.desktop.catalog.v2", components: {}, dataModel: {} };
    expect(withoutTaskProgressSurfaces({ [question.surfaceId]: question, [progress.surfaceId]: progress })).toEqual({
      [question.surfaceId]: question,
    });
  });
});

import { reconcileQuestionSurfaces } from "./pollState";
it("drops stale question controls from the authoritative poll even if delete events were lost", () => {
  const surface = { surfaceId: "question:old", catalogId: "alphonse.desktop.catalog.v2", components: {}, dataModel: {} };
  expect(reconcileQuestionSurfaces({"question:old":surface,"scheduled-task:one":{...surface,surfaceId:"scheduled-task:one"}},[])).toEqual({"scheduled-task:one":{...surface,surfaceId:"scheduled-task:one"}});
});
it("updates expiry and context revocations without resetting unchanged question records", () => {
  const q = { question_id:"q",task_id:"t",project_id:"",message:"Fixture",kind:"open_text" as const,choices:[],context:{text:"Context"} };
  const current=[q];
  expect(reuseQuestions(current,[{...q,context:{text:"Updated"}}])).not.toBe(current);
  expect(reuseQuestions(current,[{...q,expires_at:"2026-10-30T00:00:00Z"}])).not.toBe(current);
});
