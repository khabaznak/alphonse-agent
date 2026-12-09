import { useEffect, useState } from "react";
import { diagnosticCopy, type DiagnosticAction, type DiagnosticReceipt, type IntegrationDiagnostic } from "./integrationDiagnostic";

export function IntegrationCheckOutcome({ diagnostic, timezone }: { diagnostic: DiagnosticReceipt; timezone?: string }) {
  const copy = diagnosticCopy();
  const formatter = new Intl.DateTimeFormat(copy.language, { dateStyle: "medium", timeStyle: "short", timeZone: timezone });
  const outcome = diagnostic.phase === "credential" && diagnostic.disposition === "transport_failed"
    ? copy.renewalUnavailable : copy.result[diagnostic.disposition];
  return <>
    <dt>{copy.checked}</dt>
    <dd>{outcome}{diagnostic.count !== undefined && <> · {diagnostic.count.toLocaleString(copy.language)} {copy[diagnostic.unit]}</>}
      {diagnostic.phase !== "settings" && <>{" · "}<time dateTime={diagnostic.attempted_at}>
        {formatter.format(new Date(diagnostic.attempted_at))}
      </time></>}
    </dd>
  </>;
}

export function IntegrationDiagnosticCard({ diagnostic, messageId, timezone, pending, unavailable, onAction, onCancel }: {
  diagnostic: IntegrationDiagnostic;
  messageId: string;
  timezone?: string;
  pending?: boolean;
  unavailable?: boolean;
  onCancel?: (action: DiagnosticAction) => void;
  onAction?: (diagnostic: IntegrationDiagnostic, action: DiagnosticAction) => void;
}) {
  const copy = diagnosticCopy();
  const [expiredAction, setExpiredAction] = useState("");
  const actionId = diagnostic.action?.id;
  const expires = Date.parse(diagnostic.action?.expires_at ?? diagnostic.expires_at);
  useEffect(() => {
    const delay = expires - Date.now();
    if (delay <= 0 || !actionId) return;
    const timer = window.setTimeout(() => setExpiredAction(actionId), delay + 1);
    return () => window.clearTimeout(timer);
  }, [actionId, expires]);
  const action = expiredAction !== actionId && Date.now() < expires && !unavailable && diagnostic.action;
  const verifying = diagnostic.recheck_status === "checking" || (pending && action && action.kind === "recheck");
  const opening = pending && action && action.kind !== "recheck";
  const status = diagnostic.recheck_status;
  const current = diagnostic.recheck ?? (diagnostic.maintenance?.phase === "settings" ? diagnostic.maintenance : diagnostic);
  return <section className="conversation-readback-status integration-diagnostic-card" lang={copy.language}
      aria-label={copy.label} id={`integration-diagnostic-${messageId}`} tabIndex={-1}>
    <strong>{copy.label}</strong>
    <div role="status">
      <dl>
        <dt>{copy.connection}</dt><dd>{current.configured === "yes" ? copy.configured : current.configured === "no" ? copy.unconfigured : copy.unknown}</dd>
        <dt>{copy.access}</dt><dd>{copy[current.authorization]}</dd>
        <IntegrationCheckOutcome diagnostic={current} timezone={timezone} />
      </dl>
      {diagnostic.maintenance && <p>{copy.maintenance[diagnostic.maintenance.kind]}</p>}
      {verifying ? <p>{copy.verifying}</p> : opening ? <p>{copy.opening}</p> : unavailable && <p>{copy.noAction}</p>}
      {(status === "failed" || status === "interrupted" || status === "cancelled") && <p>{copy[status]}</p>}
    </div>
    {verifying && diagnostic.action?.kind === "recheck" && onCancel && <button type="button"
      onClick={() => { if (diagnostic.action) onCancel(diagnostic.action); }}>{copy.stop}</button>}
    {action && onAction && !diagnostic.recheck_status && <button type="button"
      disabled={pending} onClick={() => onAction(diagnostic, action)}>{copy.action[action.kind]}</button>}
  </section>;
}
