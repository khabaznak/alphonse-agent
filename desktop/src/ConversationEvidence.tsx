import "./conversationEvidence.css";

const EVIDENCE_ROWS = {
  settings: {
    en: ["Integration settings", "Read", "Alphonse read which integrations are enabled in Settings."],
    es: ["Ajustes de integraciones", "Consultados", "Alphonse consultó qué integraciones están habilitadas en Ajustes."],
  },
  unchecked: {
    en: ["Provider connection", "Unchecked", "The Settings read did not test any provider connection."],
    es: ["Conexión con el proveedor", "Sin comprobar", "La consulta de Ajustes no comprobó ninguna conexión con un proveedor."],
  },
  settings_unverified: {
    en: ["Integration settings", "Unverified", "The log could not verify the Settings read."],
    es: ["Ajustes de integraciones", "Sin verificar", "El registro no pudo verificar la consulta de Ajustes."],
  },
  connection_checked: {
    en: ["MCP connection", "Checked", "The server returned its list of tools during this request."],
    es: ["Conexión MCP", "Comprobada", "El servidor devolvió su lista de herramientas durante esta solicitud."],
  },
  connection_failed: {
    en: ["MCP connection", "Check failed", "Alphonse could not verify the connection during this request."],
    es: ["Conexión MCP", "Falló la comprobación", "Alphonse no pudo verificar la conexión durante esta solicitud."],
  },
  not_dispatched: {
    en: ["Tool access", "Did not run", "A prerequisite or access check did not pass."],
    es: ["Acceso a la herramienta", "No se ejecutó", "No se cumplió un requisito previo o una comprobación de acceso."],
  },
  source_failed: {
    en: ["Source check", "Failed", "The check did not return a verified result."],
    es: ["Consulta de la fuente", "Fallida", "La consulta no devolvió un resultado verificado."],
  },
  source_pending: {
    en: ["Source result", "Pending", "A source reported a pending result."],
    es: ["Resultado de la fuente", "Pendiente", "Una fuente informó que su resultado estaba pendiente."],
  },
  pending_tool: {
    en: ["Tool request", "Unconfirmed", "A tool request was recorded. The log has no confirmation that it ran."],
    es: ["Solicitud de herramienta", "Sin confirmar", "Se registró una solicitud de herramienta. El registro no confirma que se haya ejecutado."],
  },
  effect_unconfirmed: {
    en: ["Action effect", "Unconfirmed", "An action may have run. The log could not confirm its effect."],
    es: ["Efecto de la acción", "Sin confirmar", "Es posible que se ejecutara una acción. El registro no pudo confirmar su efecto."],
  },
  source_withheld: {
    en: ["Earlier evidence", "Withheld", "Earlier evidence is unavailable for this request."],
    es: ["Evidencia anterior", "Retenida", "La evidencia anterior no está disponible para esta solicitud."],
  },
  interrupted: {
    en: ["Request", "Interrupted", "Work stopped before the outcome could be confirmed."],
    es: ["Solicitud", "Interrumpida", "El trabajo se detuvo antes de que se pudiera confirmar el resultado."],
  },
  cancelled: {
    en: ["Request", "Cancelled", "This request was cancelled."],
    es: ["Solicitud", "Cancelada", "Se canceló esta solicitud."],
  },
} as const;

type EvidenceRow = keyof typeof EVIDENCE_ROWS;
type Language = "en" | "es";

const LABELS = {
  en: { evidence: "Evidence for this request", scope: "Scope", conversation: "This conversation" },
  es: { evidence: "Evidencia de esta solicitud", scope: "Alcance", conversation: "Esta conversación" },
} as const;

const STATUS_TONES: Partial<Record<EvidenceRow, "verified" | "uncertain" | "restricted">> = {
  interrupted: "uncertain", settings: "verified", connection_checked: "verified", settings_unverified: "uncertain",
  connection_failed: "uncertain", source_failed: "uncertain", source_pending: "uncertain",
  pending_tool: "uncertain", effect_unconfirmed: "uncertain", not_dispatched: "restricted", source_withheld: "restricted",
};

const SUMMARY = {
  cancelled: { en: "Cancelled", es: "Cancelada" },
  interrupted: { en: "Outcome unconfirmed", es: "Resultado sin confirmar" },
  source_withheld: { en: "Evidence withheld", es: "Evidencia retenida" },
  effect_unconfirmed: { en: "Effect unconfirmed", es: "Efecto sin confirmar" },
  pending_tool: { en: "Tool request unconfirmed", es: "Solicitud de herramienta sin confirmar" },
  source_pending: { en: "Source reported pending", es: "Resultado pendiente según la fuente" },
  not_dispatched: { en: "Tool did not run", es: "La herramienta no se ejecutó" },
  connection_failed: { en: "Check failed", es: "Falló la comprobación" },
  source_failed: { en: "Check failed", es: "Falló la consulta" },
  connection_checked: { en: "Live check", es: "Comprobación en vivo" },
  settings_unverified: { en: "Settings unverified", es: "Ajustes sin verificar" },
  settings: { en: "Settings read", es: "Consulta de Ajustes" },
} as const;

const SUMMARY_ORDER = Object.keys(SUMMARY) as (keyof typeof SUMMARY)[];

// Exact outcomes from the actor-scoped Work log projection. Never use a tool's
// contents or a model reply as evidence of access, delivery, or provider health.
export const WITHHELD_OUTCOME = "Earlier evidence is unavailable";
const SCOPED_EVENT_OUTCOMES = new Map<string, EvidenceRow>([
  ["The tool did not run because its prerequisites or access checks did not pass", "not_dispatched"],
  ["Source reported a pending result", "source_pending"],
  ["The check failed", "source_failed"],
  ["The action may have run. Its effect is unconfirmed", "effect_unconfirmed"],
  [WITHHELD_OUTCOME, "source_withheld"],
]);

export function conversationEvidence(log: {
  status: string;
  events: { label: string; outcome: string }[];
  activity?: {
    pending_tool: boolean;
    unconfirmed_effect_count: number;
    progress?: string;
    latest?: { tool_kind: string; outcome: string } | null;
  };
} | null | undefined, language: Language) {
  const rows = new Set<EvidenceRow>();
  if (!log) return { rows: [], summary: undefined };

  for (const { label, outcome } of log.events) {
    if (label === "Read enabled integration settings") {
      if (outcome === "Configuration read. Provider health requires a separate check") {
        rows.add("settings");
        rows.add("unchecked");
      } else if (outcome === "Settings read could not be verified") {
        rows.add("settings_unverified");
      }
    } else if (label === "MCP connection check") {
      if (outcome === "Server returned a tool catalog") rows.add("connection_checked");
      else if (outcome === "Connection check failed" || outcome === "The check failed") rows.add("connection_failed");
    }
    const scoped = SCOPED_EVENT_OUTCOMES.get(outcome);
    if (scoped && !(scoped === "source_failed" && label === "MCP connection check")) rows.add(scoped);
  }

  const latest = log.activity?.latest;
  if (latest?.tool_kind === "mcp_connection") {
    if (latest.outcome === "recorded") rows.add("connection_checked");
    if (latest.outcome === "source_failed") rows.add("connection_failed");
  }
  if (latest?.outcome === "source_withheld") rows.add("source_withheld");
  if (latest?.outcome === "not_dispatched") rows.add("not_dispatched");
  if (latest?.outcome === "source_pending" || log.activity?.progress === "source_pending") rows.add("source_pending");
  if (latest?.outcome === "effect_unconfirmed" || (log.activity?.unconfirmed_effect_count ?? 0) > 0) rows.add("effect_unconfirmed");
  if (log.status === "running" && log.activity?.pending_tool) rows.add("pending_tool");
  if (log.status === "cancelled") rows.add("cancelled");
  if (log.status === "interrupted") rows.add("interrupted");

  const summaryRow = SUMMARY_ORDER.find((row) => rows.has(row));
  return { rows: [...rows], summary: summaryRow && SUMMARY[summaryRow][language] };
}

export function ConversationEvidence({ rows, language }: { rows: EvidenceRow[]; language: Language }) {
  if (rows.length === 0) return null;
  const labels = LABELS[language];
  return <section className="conversation-evidence" aria-label={labels.evidence} lang={language}>
    <p className="conversation-evidence-scope"><strong>{labels.scope}</strong> {labels.conversation}</p>
    <ul>
      {rows.map((row) => {
        const [source, status, detail] = EVIDENCE_ROWS[row][language];
        return <li key={row}>
          <strong>{source}</strong>
          <span className="conversation-evidence-status" data-tone={STATUS_TONES[row]}>{status}</span>
          <p>{detail}</p>
        </li>;
      })}
    </ul>
  </section>;
}
