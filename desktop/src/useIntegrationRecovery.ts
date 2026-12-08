import { useCallback, useEffect, useRef, useState } from "react";
import { daemonRequest } from "./api";
import type { DiagnosticAction, DiagnosticSettingsTarget, IntegrationDiagnostic } from "./integrationDiagnostic";

type Activation = { pending?: boolean; unavailable?: boolean };
type DiagnosticActionReply = { status: "settings"; connection_id: string } | { status: "checking" | "complete" | "cancelled" | "failed" };

export function useIntegrationRecovery({ owner, refreshHistory, openSettings }: {
  owner: string;
  refreshHistory: () => void;
  openSettings: (target: DiagnosticSettingsTarget, messageId: string) => void;
}) {
  const scope = useRef(owner);
  scope.current = owner;
  const callbacks = useRef({ refreshHistory, openSettings });
  callbacks.current = { refreshHistory, openSettings };
  const actions = useRef(new Map<string, Activation>());
  const cancellations = useRef(new Set<string>());
  const [activations, setActivations] = useState<{ owner: string; states: Map<string, Activation> }>({ owner, states: new Map() });

  useEffect(() => {
    actions.current.clear();
    cancellations.current.clear();
  }, [owner]);

  const mark = useCallback((action: DiagnosticAction, state?: Activation) => {
    if (state) actions.current.set(action.id, state);
    else actions.current.delete(action.id);
    setActivations({ owner, states: new Map(actions.current) });
  }, [owner]);

  const activate = useCallback(async (messageId: string, diagnostic: IntegrationDiagnostic, action: DiagnosticAction) => {
    if (!owner || actions.current.has(action.id) || Date.parse(action.expires_at ?? diagnostic.expires_at) <= Date.now()) return;
    mark(action, { pending: true });
    if (action.kind === "recheck") document.getElementById(`integration-diagnostic-${messageId}`)?.focus();
    try {
      const result = await daemonRequest<DiagnosticActionReply>("desktop_integration_diagnostic_action", { user: owner, action_id: action.id });
      if (scope.current !== owner) return;
      if (action.kind !== "recheck" && result.status === "settings" && typeof result.connection_id === "string" && result.connection_id) {
        mark(action);
        callbacks.current.openSettings({ owner, messageId, connectionId: result.connection_id, actionId: action.id, kind: action.kind, diagnostic }, messageId);
        return;
      }
      if (action.kind === "recheck" && (result.status === "checking" || result.status === "complete" || result.status === "cancelled" || result.status === "failed")) {
        callbacks.current.refreshHistory();
        return;
      }
      mark(action, { unavailable: true });
    } catch {
      if (scope.current === owner) mark(action, { unavailable: true });
    }
    if (scope.current === owner) callbacks.current.refreshHistory();
  }, [mark, owner]);

  const cancel = useCallback(async (action: DiagnosticAction) => {
    if (!owner || action.kind !== "recheck" || cancellations.current.has(action.id)) return;
    cancellations.current.add(action.id);
    try {
      await daemonRequest("desktop_integration_diagnostic_cancel", { user: owner, action_id: action.id });
    } finally {
      if (scope.current === owner) {
        cancellations.current.delete(action.id);
        callbacks.current.refreshHistory();
      }
    }
  }, [owner]);

  const activationState = useCallback((action?: DiagnosticAction) => {
    return action && activations.owner === owner ? activations.states.get(action.id) : undefined;
  }, [activations, owner]);

  return { activate, cancel, activationState };
}
