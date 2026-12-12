export const INTEGRATION_AUTHORITY_CHANGED = "alphonse-integration-authority-changed";

const maintenanceKinds = ["grant_access", "renew_access", "reconnect"] as const;
const actionKinds = [...maintenanceKinds, "recheck"] as const;
const dispositions = [
  "verified", "missing_grant", "denied", "renewal_required", "reconnect_required", "ambiguous",
  "credential_busy", "rate_limited", "transport_failed", "incomplete", "unknown", "maintenance_confirmed",
] as const;
const states = ["yes", "no", "unknown"] as const;
type Truth = typeof states[number];
export type MaintenanceKind = typeof maintenanceKinds[number];
export type DiagnosticAction = { kind: typeof actionKinds[number]; id: string; expires_at?: string };
export type DiagnosticReceipt = {
  version: 1;
  receipt_id: string;
  provider: "gmail";
  capability: "inbox_unread";
  unit: "messages" | "threads";
  phase: "preflight" | "credential" | "provider" | "verification" | "settings";
  disposition: typeof dispositions[number];
  contact: Truth;
  configured: Truth;
  authorization: "granted" | "missing" | "denied" | "unknown";
  credential: "current" | "expired" | "reconnect_required" | "busy" | "unknown";
  attempted_at: string;
  expires_at: string;
  count?: number;
};
export type IntegrationDiagnostic = DiagnosticReceipt & {
  maintenance?: DiagnosticReceipt & ({ kind: MaintenanceKind; completed_at: string } | { kind: "automatic" });
  recheck_status?: "checking" | "complete" | "cancelled" | "failed" | "interrupted";
  recheck?: DiagnosticReceipt;
  action?: DiagnosticAction;
};
export type DiagnosticSettingsTarget = {
  owner: string;
  connectionId: string;
  actionId: string;
  kind: MaintenanceKind;
  diagnostic: IntegrationDiagnostic;
  timezone?: string;
  messageId: string;
};

function map(value: unknown): Record<string, unknown> | undefined {
  return value && typeof value === "object" && !Array.isArray(value) ? value as Record<string, unknown> : undefined;
}

function oneOf<const T extends string>(values: readonly T[], value: unknown): value is T {
  return typeof value === "string" && values.includes(value as T);
}

function timestamp(value: unknown): value is string {
  return typeof value === "string" && /^\d{4}-\d{2}-\d{2}T.*(?:Z|[+-]\d{2}:\d{2})$/.test(value)
    && Number.isFinite(Date.parse(value));
}

function opaqueRef(value: unknown): value is string {
  return typeof value === "string" && /^[a-zA-Z0-9_-]{16,120}$/.test(value);
}

function decodeReceipt(item: Record<string, unknown>): DiagnosticReceipt | undefined {
  if (item.version !== 1 || item.provider !== "gmail" || item.capability !== "inbox_unread"
    || !opaqueRef(item.receipt_id) || !oneOf(["messages", "threads"], item.unit)
    || !oneOf(["preflight", "credential", "provider", "verification", "settings"], item.phase)
    || !oneOf(dispositions, item.disposition)
    || !oneOf(states, item.contact) || !oneOf(states, item.configured)
    || !oneOf(["granted", "missing", "denied", "unknown"], item.authorization)
    || !oneOf(["current", "expired", "reconnect_required", "busy", "unknown"], item.credential)
    || !timestamp(item.attempted_at) || !timestamp(item.expires_at) || Date.parse(item.expires_at) <= Date.parse(item.attempted_at)) return;
  if (item.phase === "settings" && item.disposition !== "maintenance_confirmed") return;
  if (item.disposition === "maintenance_confirmed" && item.phase !== "settings"
    && !(item.phase === "credential" && item.change === "credential" && item.credential === "current"
         && item.authorization === "granted" && item.contact === "no" && item.configured === "yes")) return;
  const result: DiagnosticReceipt = {
    version: 1, receipt_id: item.receipt_id, provider: "gmail", capability: "inbox_unread", unit: item.unit,
    phase: item.phase, disposition: item.disposition, contact: item.contact, configured: item.configured,
    authorization: item.authorization, credential: item.credential, attempted_at: item.attempted_at,
    expires_at: item.expires_at,
  };
  if (item.disposition === "verified") {
    if (item.authorization !== "granted" || item.contact !== "yes" || item.phase !== "verification"
      || typeof item.count !== "number" || !Number.isSafeInteger(item.count) || item.count < 0) return;
    result.count = item.count;
  }
  return result;
}

export function decodeIntegrationDiagnostic(value: unknown): IntegrationDiagnostic | undefined {
  const item = map(value);
  const receipt = item && decodeReceipt(item);
  if (!item || !receipt) return;
  const result: IntegrationDiagnostic = receipt;
  const maintenance = map(item.maintenance);
  const maintenanceReceipt = maintenance && decodeReceipt(maintenance);
  if (maintenance && maintenanceReceipt?.phase === "settings" && maintenanceReceipt.unit === receipt.unit
    && oneOf(maintenanceKinds, maintenance.kind) && timestamp(maintenance.completed_at)) {
    result.maintenance = { ...maintenanceReceipt, kind: maintenance.kind, completed_at: maintenance.completed_at };
  } else if (maintenanceReceipt?.phase === "credential" && maintenanceReceipt.disposition === "maintenance_confirmed"
    && maintenanceReceipt.unit === receipt.unit && maintenanceReceipt.receipt_id !== receipt.receipt_id
    && Date.parse(maintenanceReceipt.attempted_at) <= Date.parse(receipt.attempted_at)) {
    result.maintenance = { ...maintenanceReceipt, kind: "automatic" };
  }
  if (oneOf(["checking", "complete", "cancelled", "failed", "interrupted"], item.recheck_status)) result.recheck_status = item.recheck_status;
  const recheck = map(item.recheck);
  const recheckReceipt = recheck && decodeReceipt(recheck);
  if (result.recheck_status === "complete" && recheckReceipt && recheckReceipt.unit === receipt.unit && recheckReceipt.phase !== "settings") {
    result.recheck = recheckReceipt;
  }
  const action = map(item.action);
  if (action && oneOf(actionKinds, action.kind) && opaqueRef(action.id)
    && ((action.kind === "grant_access" && item.disposition === "missing_grant")
      || (action.kind === "renew_access" && item.disposition === "renewal_required")
      || (action.kind === "reconnect" && item.disposition === "reconnect_required")
      || (action.kind === "recheck" && result.maintenance?.phase === "settings" && (result.recheck_status === undefined || result.recheck_status === "checking")))) {
    result.action = { kind: action.kind, id: action.id, ...(timestamp(action.expires_at) ? { expires_at: action.expires_at } : {}) };
  }
  return result;
}

const copy = {
  en: {
    label: "Gmail Inbox check",
    connection: "Account",
    configured: "Configured",
    connected: "Connected",
    unconfigured: "Connection needed",
    unknown: "Unknown",
    access: "Inbox access",
    granted: "Granted",
    missing: "Grant needed",
    denied: "Denied",
    checked: "Last check",
    renewalUnavailable: "Gmail access renewal was temporarily unavailable",
    maintenance: { automatic: "Gmail access renewed automatically", grant_access: "Inbox access saved", renew_access: "Gmail access refreshed", reconnect: "Gmail account reconnected" },
    action: { grant_access: "Review Inbox access", renew_access: "Review access renewal", reconnect: "Review reconnection", recheck: "Recheck Gmail Inbox" },
    result: {
      verified: "Verified",
      missing_grant: "Blocked before contacting Gmail",
      denied: "Access denied",
      renewal_required: "Access renewal needed",
      reconnect_required: "Reconnection needed",
      ambiguous: "More than one account has Inbox access",
      credential_busy: "Credentials were busy",
      rate_limited: "Gmail limited requests",
      transport_failed: "Connection to Gmail failed",
      incomplete: "Gmail replied with insufficient information",
      unknown: "Inbox count unverified",
      maintenance_confirmed: "Inbox count unverified",
    },
    grantTitle: "Grant Gmail Inbox access",
    grantDescription: "Allow Alphonse to check your unread message count in private Desktop conversations.",
    grantContentDescription: "Allow Alphonse to check your unread count and search and summarize Inbox mail in private Desktop conversations. For summaries, matching excerpts go to your configured AI model.",
    grantContentTitle: "Grant Inbox content access",
    gmailTelegram: {
      heading: "Gmail results in Telegram",
      description: "Allow Alphonse to send Gmail search results for the selected label to your linked private Telegram chat. This permission stays active while the label grant and chat link are valid. Telegram receives the reply.",
      needsLink: "Link one private Telegram chat in Integrations to allow Gmail results there.",
      inbox: "Inbox",
      enabled: "Allowed",
      disabled: "Off",
      allow: "Allow private Telegram results",
      stop: "Stop private Telegram results",
      saved: "Telegram delivery permission saved.",
      removed: "Telegram delivery permission removed.",
      failed: "Telegram delivery permission could not be saved. Check the linked chat and Gmail access and try again.",
    },
    grantSubmit: "Authorize Inbox access",
    grantContentSubmit: "Authorize Inbox content access",
    accountUnavailable: "The selected Gmail account is unavailable.",
    maintenancePending: "Checking that the change was saved…",
    expiredAction: "This recovery expired. Return to the conversation to check its current status.",
    contentOptions: "Inbox content permissions",
    failedSave: "The change could not be confirmed.",
    noAction: "This recovery is no longer available.",
    verifying: "Checking Gmail Inbox…",
    cancelled: "Inbox recheck stopped",
    failed: "Inbox recheck could not be completed",
    interrupted: "Inbox recheck was interrupted",
    stop: "Stop recheck",
    opening: "Opening Gmail settings…",
    messages: "unread messages", threads: "unread threads",
    back: "Back to Conversation",
    reconnectPending: "Finish connecting in your browser. The Inbox count will still need a check.",
    optionalContent: "Review Inbox content access",
    renew: "Refresh access",
    reconnect: "Reconnect",
    cancel: "Cancel",
    duration: "Access duration",
    standing: "Until revoked",
    timed: "Choose an end date",
    expires: "Inbox access expires (local time)",
  },
  es: {
    label: "Comprobación de Recibidos de Gmail",
    connection: "Cuenta",
    configured: "Configurada",
    connected: "Conectada",
    unconfigured: "Falta conectar la cuenta",
    unknown: "Sin confirmar",
    access: "Acceso a Recibidos",
    granted: "Concedido",
    missing: "Falta autorización",
    denied: "Denegado",
    checked: "Última comprobación",
    renewalUnavailable: "La renovación del acceso a Gmail no estuvo disponible temporalmente",
    maintenance: { automatic: "Se renovó automáticamente el acceso a Gmail", grant_access: "Se guardó el acceso a Recibidos", renew_access: "Se renovó el acceso a Gmail", reconnect: "Se reconectó la cuenta de Gmail" },
    action: { grant_access: "Revisar acceso a Recibidos", renew_access: "Revisar renovación del acceso", reconnect: "Revisar reconexión", recheck: "Volver a comprobar Recibidos de Gmail" },
    result: {
      verified: "Verificada",
      missing_grant: "Bloqueada antes de contactar a Gmail",
      denied: "Acceso denegado",
      renewal_required: "Hace falta renovar el acceso",
      reconnect_required: "Hace falta reconectar la cuenta",
      ambiguous: "Hay más de una cuenta con acceso a Recibidos",
      credential_busy: "Las credenciales estaban ocupadas",
      rate_limited: "Gmail limitó las solicitudes",
      transport_failed: "Falló la conexión con Gmail",
      incomplete: "Gmail respondió con información insuficiente",
      unknown: "Conteo de Recibidos sin verificar",
      maintenance_confirmed: "Conteo de Recibidos sin verificar",
    },
    grantTitle: "Dar acceso a Recibidos de Gmail",
    grantDescription: "Permite que Alphonse consulte el número de mensajes sin leer en conversaciones privadas de Desktop.",
    grantContentDescription: "Permite que Alphonse consulte el conteo, busque y resuma mensajes de Recibidos en conversaciones privadas de Desktop. Para elaborar resúmenes, envía los fragmentos pertinentes al modelo de IA configurado.",
    grantContentTitle: "Dar acceso al contenido de Recibidos",
    gmailTelegram: {
      heading: "Resultados de Gmail en Telegram",
      description: "Permite que Alphonse envíe los resultados de las búsquedas de Gmail para la etiqueta seleccionada a tu chat privado vinculado de Telegram. El permiso sigue activo mientras estén vigentes el acceso a la etiqueta y la vinculación del chat. Telegram recibe la respuesta.",
      needsLink: "Vincula un chat privado de Telegram en Integraciones para recibir allí los resultados de Gmail.",
      inbox: "Recibidos",
      enabled: "Permitido",
      disabled: "Desactivado",
      allow: "Permitir resultados en Telegram privado",
      stop: "Dejar de recibir resultados en Telegram privado",
      saved: "Se guardó el permiso de entrega en Telegram.",
      removed: "Se retiró el permiso de entrega en Telegram.",
      failed: "No se pudo guardar el permiso de entrega en Telegram. Comprueba el chat vinculado y el acceso a Gmail e inténtalo de nuevo.",
    },
    grantSubmit: "Autorizar acceso a Recibidos",
    grantContentSubmit: "Autorizar acceso al contenido de Recibidos",
    accountUnavailable: "La cuenta de Gmail seleccionada no está disponible.",
    maintenancePending: "Confirmando que se guardó el cambio…",
    expiredAction: "Esta opción de recuperación caducó. Vuelve a la conversación para consultar su estado.",
    contentOptions: "Permisos sobre el contenido de Recibidos",
    failedSave: "No se pudo confirmar el cambio.",
    noAction: "Esta opción de recuperación ya no está disponible.",
    verifying: "Comprobando Recibidos de Gmail…",
    cancelled: "Se detuvo la comprobación de Recibidos",
    failed: "No se pudo completar la comprobación de Recibidos",
    interrupted: "Se interrumpió la comprobación de Recibidos",
    stop: "Detener comprobación",
    opening: "Abriendo ajustes de Gmail…",
    messages: "mensajes sin leer", threads: "hilos sin leer",
    back: "Volver a la conversación",
    reconnectPending: "Termina de conectar la cuenta en el navegador. El conteo de Recibidos aún requiere una comprobación.",
    optionalContent: "Revisar acceso al contenido de Recibidos",
    renew: "Renovar acceso",
    reconnect: "Reconectar",
    cancel: "Cancelar",
    duration: "Duración del acceso",
    standing: "Hasta revocarlo",
    timed: "Elegir fecha de vencimiento",
    expires: "El acceso a Recibidos vence (hora local)",
  },
};

export function diagnosticCopy(locale = typeof navigator === "undefined" ? "en" : navigator.language) {
  const language = /^es(?:-|$)/i.test(locale) ? "es" : "en";
  return { ...copy[language], language };
}
