import { useCallback, useLayoutEffect, useRef } from "react";
import type { ChatMessage } from "./types";

const BOTTOM_GAP = 24;
const REPLY_INSET = 12;
const MESSAGE_SELECTOR = "[data-conversation-message-id]";

type ReadingAnchor = { messageId: string; offset: number };
type ScrollPosition = { following: boolean; anchor?: ReadingAnchor };

function messageElement(timeline: HTMLElement, messageId: string): HTMLElement | undefined {
  return Array.from(timeline.querySelectorAll<HTMLElement>(MESSAGE_SELECTOR)).find(
    (element) => element.dataset.conversationMessageId === messageId,
  );
}

function readingAnchor(timeline: HTMLElement): ReadingAnchor | undefined {
  const viewport = timeline.getBoundingClientRect();
  for (const message of timeline.querySelectorAll<HTMLElement>(MESSAGE_SELECTOR)) {
    const bounds = message.getBoundingClientRect();
    if (bounds.bottom > viewport.top && bounds.top < viewport.bottom && message.dataset.conversationMessageId) {
      return { messageId: message.dataset.conversationMessageId, offset: bounds.top - viewport.top };
    }
  }
}

export function useConversationScroll({ scope, visible, messages, working, progressIds }: {
  scope: string;
  visible: boolean;
  messages: readonly ChatMessage[];
  working: boolean;
  progressIds: readonly string[];
}) {
  const timelineRef = useRef<HTMLDivElement>(null);
  const position = useRef<ScrollPosition>({ following: true });
  const followedTop = useRef<number | undefined>(undefined);
  const previous = useRef({ scope, messages, working, progressIds });

  const rememberPosition = useCallback(() => {
    const timeline = timelineRef.current;
    // Clearing a disconnected timeline can itself emit a scroll-to-zero.
    // Keep only the message ID and offset until the same day is authorized.
    if (!timeline || !timeline.clientHeight || !timeline.querySelector(MESSAGE_SELECTOR)) return;
    // A drawer, reminder banner or work card can change the viewport
    // before WebKit delivers the scroll event for our last bottom jump.
    if (position.current.following && followedTop.current === timeline.scrollTop) return;
    const following = timeline.scrollHeight - timeline.scrollTop - timeline.clientHeight <= BOTTOM_GAP;
    followedTop.current = following ? timeline.scrollTop : undefined;
    position.current = { following, anchor: following ? undefined : readingAnchor(timeline) };
  }, []);

  useLayoutEffect(() => {
    const timeline = timelineRef.current;
    if (!visible || !timeline || typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(() => {
      if (!timeline.clientHeight || !position.current.following) return;
      // Do not override a scroll the user made before its event arrived.
      const bottom = timeline.scrollHeight - timeline.clientHeight;
      if (timeline.scrollTop !== followedTop.current && timeline.scrollTop < bottom - BOTTOM_GAP) return;
      timeline.scrollTop = timeline.scrollHeight;
      followedTop.current = timeline.scrollTop;
    });
    observer.observe(timeline);
    return () => observer.disconnect();
  }, [visible, scope]);

  useLayoutEffect(() => {
    const before = previous.current;
    previous.current = { scope, messages, working, progressIds };
    if (before.scope !== scope) position.current = { following: true };
    const timeline = timelineRef.current;
    if (!visible || !timeline || !timeline.clientHeight || before.scope !== scope) return;

    const last = messages.at(-1);
    const priorLast = before.messages.at(-1);
    const newTail = last && last.id !== priorLast?.id;
    // Removing a card can clamp scrollTop before a retry notice reduces
    // the viewport. Keep following through that layout change too.
    const progressChanged = progressIds.length !== before.progressIds.length
      || progressIds.some((id, index) => before.progressIds[index] !== id);
    const { following, anchor } = position.current;
    // An incoming answer, question or progress update never takes the
    // reader away from an earlier paragraph.
    if (!following && (anchor || before.messages.length)) {
      const element = anchor && messageElement(timeline, anchor.messageId);
      if (element && anchor) {
        const offset = element.getBoundingClientRect().top - timeline.getBoundingClientRect().top;
        if (Math.abs(offset - anchor.offset) >= 1) timeline.scrollTop += offset - anchor.offset;
      }
      return;
    }

    if (!newTail && !progressChanged && working === before.working) return;

    const reply = newTail && priorLast && last.role === "assistant" ? messageElement(timeline, last.id) : undefined;
    const bounds = reply?.getBoundingClientRect();
    if (last && reply && bounds && bounds.height > timeline.clientHeight - BOTTOM_GAP) {
      timeline.scrollTop += bounds.top - timeline.getBoundingClientRect().top - REPLY_INSET;
      const rememberReply = () => {
        position.current = { following: false, anchor: {
          messageId: last.id, offset: reply.getBoundingClientRect().top - timeline.getBoundingClientRect().top,
        } };
      };
      rememberReply();
      // WebKit can settle the scrollbar width after layout, rewrapping
      // earlier paragraphs. Keep the inset only until the reader moves.
      if (typeof ResizeObserver === "undefined") return;
      let pinned = timeline.scrollTop;
      const observer = new ResizeObserver(() => {
        if (timeline.scrollTop !== pinned || !timeline.clientHeight) {
          observer.disconnect();
          return;
        }
        const offset = reply.getBoundingClientRect().top - timeline.getBoundingClientRect().top;
        if (Math.abs(offset - REPLY_INSET) < 1) return;
        timeline.scrollTop += offset - REPLY_INSET;
        pinned = timeline.scrollTop;
        rememberReply();
      });
      observer.observe(reply);
      return () => observer.disconnect();
    }
    timeline.scrollTop = timeline.scrollHeight;
    followedTop.current = timeline.scrollTop;
    position.current = { following: true };
  }, [messages, progressIds, scope, visible, working]);

  return { timelineRef, rememberPosition };
}
