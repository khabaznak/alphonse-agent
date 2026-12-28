import { useCallback, useEffect, useRef, useState, type Dispatch, type SetStateAction } from "react";
import { daemonRequest } from "./api";
import type { OwnerConversation } from "./ownerConversation";
import type { OwnerSavedDraft } from "./OwnerSavedDrafts";

type Attempt = { draft: OwnerSavedDraft; text: string; conversation: OwnerConversation };

export function useOwnerComposerDrafts(conversation: OwnerConversation | null, setPrompt: Dispatch<SetStateAction<string>>,
    watch?: { data?: { drafts: OwnerSavedDraft[] }; legacy: boolean }) {
  const current = useRef(conversation);
  current.current = conversation;
  const [snapshot, setSnapshot] = useState<{ conversation: OwnerConversation; items: OwnerSavedDraft[] }>();
  const [notice, setNotice] = useState<{ conversation: OwnerConversation; message: string; id?: string }>();
  const [sending, setSending] = useState("");
  const inFlight = useRef(false);
  const uncertain = useRef<Attempt | null>(null);
  const generation = useRef(0);
  const legacy = watch?.legacy ?? true;
  const receipts = legacy ? (snapshot?.conversation === conversation ? snapshot?.items : undefined) : watch?.data?.drafts;
  const loaded = !!conversation && !!receipts;
  const drafts = receipts?.filter(item => item.id !== sending) ?? [];

  const observe = useCallback((items: OwnerSavedDraft[]) => {
    const attempt = uncertain.current;
    if (attempt && attempt.conversation === conversation) {
      const receipt = items.find(item => item.id === attempt.draft.id &&
        item.active_message_id === attempt.draft.active_message_id && item.prompt === attempt.draft.prompt);
      if (receipt?.resolution === "submitted") {
        setPrompt(text => text === attempt.text ? "" : text);
        uncertain.current = null;
      } else if (receipt?.resolution === "not_submitted") uncertain.current = null;
    }
    setNotice(previous => previous?.id && items.some(item => item.id === previous.id && item.resolution !== "unresolved")
      ? undefined : previous);
  }, [conversation, setPrompt]);

  // A notification can beat a lost submit response. Recheck the immutable
  // receipt after the attempt settles as well as when a new list arrives.
  useEffect(() => {
    if (!legacy && receipts && !sending) observe(receipts);
  }, [legacy, receipts, sending, observe]);
  useEffect(() => {
    ++generation.current;
    setSnapshot(undefined);
  }, [conversation, legacy]);

  const refreshDrafts = useCallback(async () => {
    const request = generation.current;
    const {items} = await daemonRequest<{items: OwnerSavedDraft[]}>("experimental_owner_composer_list", {});
    if (!conversation || current.current !== conversation || generation.current !== request || !Array.isArray(items)) return;
    setSnapshot({conversation, items});
    observe(items);
  }, [conversation, observe]);

  function canSend(prompt: string, originalText: string) {
    if (!conversation) return false;
    if (!loaded) {
      setNotice({conversation, message: "I couldn’t check saved drafts. Try again when they load."});
      return false;
    }
    const duplicate = drafts.find(item => item.resolution === "unresolved" && item.prompt === prompt);
    if (duplicate) {
      // A blocked retry after restart has no in-memory attempt yet. Only clear
      // this exact text if the corresponding saved submission is confirmed.
      uncertain.current = { conversation, draft: duplicate, text: originalText };
      setNotice({conversation, id: duplicate.id, message: "Check this message in Saved message drafts before sending it again."});
      return false;
    }
    setNotice(undefined);
    return !inFlight.current;
  }

  async function submit(mode: "queue" | "steer", text: string, activeId: string) {
    if (!conversation || inFlight.current) return;
    const draft: OwnerSavedDraft = {id: crypto.randomUUID().replaceAll("-", ""), prompt: text.trim(),
      active_message_id: activeId, resolution: "unresolved"};
    const {id, prompt, active_message_id} = draft;
    inFlight.current = true;
    setSending(id);
    let saved = false;
    try {
      const copy = await daemonRequest<{id: string; status: string}>("experimental_owner_composer_save", {id, prompt, active_message_id});
      if (current.current !== conversation) return;
      if (copy.id !== id || copy.status !== "saved") throw new Error("save unconfirmed");
      saved = true;
      if (mode === "queue") {
        if (await conversation.queueFollowup(prompt, activeId, id) !== "queued") throw new Error("not queued");
      } else {
        const reply = await daemonRequest<{id: string; status: string}>("experimental_owner_steer_add", {active_message_id, request_id: id, prompt});
        if (reply.id !== id || !["accepted", "included_in_planning"].includes(reply.status)) throw new Error("not accepted");
      }
      if (current.current !== conversation) return;
      draft.resolution = "submitted";
      setPrompt(value => value === text ? "" : value);
    } catch {
      if (current.current !== conversation) return;
      if (saved) {
        uncertain.current = {conversation, draft, text};
        setNotice({conversation, id, message: "I couldn’t confirm this submission. Check it in Saved message drafts."});
      } else {
        setNotice({conversation, message: "I couldn’t save this draft. Nothing was sent. Check your saved drafts and try again."});
      }
    } finally {
      inFlight.current = false;
      setSending("");
      if (saved && current.current === conversation) {
        // A poll started between save and add may still return an unresolved copy.
        ++generation.current;
        setSnapshot(previous => previous?.conversation === conversation
          ? {conversation, items: [...previous.items.filter(item => item.id !== id), draft]} : previous);
      }
    }
  }

  async function check(draft: OwnerSavedDraft) {
    if (!conversation || draft.resolution !== "unresolved") return;
    try {
      const result = await daemonRequest<Pick<OwnerSavedDraft, "id" | "resolution">>("experimental_owner_composer_reconcile", {id: draft.id});
      if (current.current !== conversation) return;
      if (result.id !== draft.id || !["submitted", "not_submitted"].includes(result.resolution)) throw new Error("unconfirmed");
      ++generation.current;
      const resolved = {...draft, resolution: result.resolution};
      setSnapshot(previous => previous?.conversation === conversation
        ? {conversation, items: previous.items.map(item => item.id === draft.id ? resolved : item)} : previous);
      observe([resolved]);
    } catch {
      if (current.current === conversation) setNotice({conversation, id: draft.id, message: "I couldn’t check the submission. Try again."});
    }
  }

  return {drafts, refreshDrafts, canSend, submit, check,
    notice: notice?.conversation === conversation ? notice.message : undefined};
}
