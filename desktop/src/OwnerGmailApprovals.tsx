import { useEffect, useRef, useState } from "react";
import type { OwnerRequest } from "./ownerConversation";
import "./ownerGmailApprovals.css";

const actions = {
  search: "search Gmail",
  read: "read a Gmail message",
  labels: "list Gmail labels",
} as const;
const choiceLabels = {
  ALLOW_ONCE: "Allow once",
  ALLOW_TOOL_ALWAYS: "Always allow this action",
  DENY_ONCE: "Deny once",
} as const;

type Choice = keyof typeof choiceLabels;
type Approval = { approval_id: string; tool: keyof typeof actions; choices: Choice[] };

function readApproval(value: unknown): value is Approval {
  if (!value || typeof value !== "object") return false;
  const { approval_id, tool, choices } = value as Record<string, unknown>;
  return typeof approval_id === "string" && approval_id.length > 0 && approval_id.length <= 128
    && typeof tool === "string" && Object.hasOwn(actions, tool)
    && Array.isArray(choices) && choices.length > 0 && new Set(choices).size === choices.length
    && choices.every(choice => typeof choice === "string" && Object.hasOwn(choiceLabels, choice));
}

async function listApprovals(request: OwnerRequest): Promise<Approval[]> {
  const result = await request<{ items?: unknown }>("owner_gmail_approval_list", {});
  const items = result?.items;
  if (!Array.isArray(items) || !items.every(readApproval)
      || new Set(items.map(item => item.approval_id)).size !== items.length) {
    throw new Error("Invalid Gmail approval list.");
  }
  return items;
}

export function OwnerGmailApprovals({ request }: { request: OwnerRequest }) {
  const [items, setItems] = useState<Approval[]>([]);
  const [enabled, setEnabled] = useState(false);
  const [notice, setNotice] = useState("");
  const choose = useRef<(id: string, choice: Choice) => void>(() => {});

  useEffect(() => {
    let mounted = true;
    let revision = 0;
    let selecting = false;
    let timer: number | undefined;
    let current: Approval[] = [];
    const accepted = new Set<string>();
    setItems([]);
    setEnabled(false);
    setNotice("");

    async function refresh(unconfirmed = "") {
      const checked = ++revision;
      try {
        const pending = await listApprovals(request);
        if (!mounted || checked !== revision) return;
        current = pending.filter(item => !accepted.has(item.approval_id));
        setItems(current);
        setEnabled(true);
        setNotice(current.some(item => item.approval_id === unconfirmed)
          ? "Alphonse couldn’t confirm your choice. This request is still waiting for a decision."
          : "");
      } catch {
        if (!mounted || checked !== revision) return;
        current = [];
        setEnabled(false);
        setNotice("The pending Google request could not be checked. Alphonse will check again.");
      } finally {
        if (mounted && checked === revision) timer = window.setTimeout(() => void refresh(unconfirmed), 1000);
      }
    }

    choose.current = (id, choice) => {
      if (selecting || !current.some(item => item.approval_id === id && item.choices.includes(choice))) return;
      selecting = true;
      ++revision;
      window.clearTimeout(timer);
      setEnabled(false);
      setNotice("Recording your choice…");
      void (async () => {
        let unconfirmed = "";
        try {
          const result = await request<{ status?: string }>("owner_gmail_approval_choose", {
            approval_id: id, choice,
          });
          if (!mounted) return;
          if (result?.status !== "accepted") throw new Error("Gmail approval was not confirmed.");
          accepted.add(id);
          setItems(items => items.filter(item => item.approval_id !== id));
        } catch {
          if (!mounted) return;
          unconfirmed = id;
          setNotice("Alphonse couldn’t confirm your choice. Checking the pending request…");
        } finally {
          if (mounted) {
            current = [];
            selecting = false;
            void refresh(unconfirmed);
          }
        }
      })();
    };

    void refresh();
    return () => {
      mounted = false;
      choose.current = () => {};
      window.clearTimeout(timer);
    };
  }, [request]);

  if (!items.length) return null;
  const alwaysOffered = items.some(({ choices }) => choices.includes("ALLOW_TOOL_ALWAYS"));
  const denyOffered = items.some(({ choices }) => choices.includes("DENY_ONCE"));
  return <section className="owner-gmail-approvals" aria-label="Gmail permission needed" aria-live="polite">
    <h2>Google needs your permission</h2>
    {items.map(item => <div className="owner-gmail-approval" key={item.approval_id} role="group" aria-label={actions[item.tool]}>
      <p>Google is asking whether to let Alphonse <strong>{actions[item.tool]}</strong> for this request.</p>
      <div className="owner-gmail-approval-choices">
        {(Object.keys(choiceLabels) as Choice[]).filter(choice => item.choices.includes(choice)).map(choice =>
          <button key={choice} type="button" className={choice === "ALLOW_ONCE" ? "owner-gmail-approval-once" : undefined}
            disabled={!enabled} onClick={() => choose.current(item.approval_id, choice)}>{choiceLabels[choice]}</button>
        )}
      </div>
    </div>)}
    {(alwaysOffered || denyOffered) && <p className="owner-gmail-approval-explanation">
      {alwaysOffered && "Google can remember approval for this action for up to 90 days. It may still ask about other actions."}
      {alwaysOffered && denyOffered && " "}
      {denyOffered && "Deny once stops this step."}
    </p>}
    {notice && <p role="status">{notice}</p>}
  </section>;
}
