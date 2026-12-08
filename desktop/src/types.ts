import type { IntegrationDiagnostic } from "./integrationDiagnostic";
import type { A2uiSurface } from "./a2ui";

export type ActivityEvent = {
  sequence: number;
  phase: string;
  label: string;
  message: string;
  speaker: string;
  task_id: string;
  message_id: string;
  user: string;
  integration_id: string;
  channel_target: string;
  occurred_at?: string;
};

export type Delivery = {
  outbox_message_id: string;
  message: string;
  kind: string;
  metadata: Record<string, unknown>;
};

export type Question = {
  question_id: string;
  respondent_user_id?: string;
  expires_at?: string;
  context?: { text?: string; artifacts?: Array<{ artifact_id?: string; name?: string; description?: string; status: string }> };
  task_id: string;
  project_id: string;
  created_at?: string;
  conversation_sequence?: number;
  message: string;
  kind: "open_text" | "yes_no" | "single_choice" | "multi_choice" | "datetime";
  choices: Array<{ id: string; label: string }>;
};

export type Project = {
  project_id: string;
  name: string;
  description: string;
  root_path: string;
  visibility: "private" | "shared";
  owner_user_id: string;
  status: "active" | "paused" | "completed" | "archived";
  archived_at: string | null;
  created_at: string;
  updated_at: string;
  is_system_home?: boolean;
};

export type MemorySession = {
  session_id: string;
  project_id: string;
  name: string;
  created_by_user_id: string;
  status: "open" | "closed";
  ledger_relative_path: string;
  created_at: string;
  updated_at: string;
  closed_at: string;
  is_general: boolean;
  is_system: boolean;
};

export type AgentDocument = { file_name: string; display_name: string; content?: string };
export type InferenceSettings = {
  provider_key: string;
  model_id: string;
  validated_at?: string;
  cli_version?: string;
  validation_error?: string;
  updated_at?: string;
};
export type WebToolsSettings = { enabled: boolean; searxng_base_url: string; search_timeout_seconds: number; fetch_timeout_seconds: number; fetch_max_chars: number; configured: boolean; available: boolean };
export type CodeModeSettings = {
  enabled: boolean; docker_bin: string; image: string; timeout_seconds: number; max_tool_calls: number; max_parallel_calls: number;
  memory_mb: number; cpu_count: number; pid_limit: number; tmpfs_mb: number;
  network_disabled: boolean; read_only_filesystem: boolean; run_as_non_root: boolean; drop_all_capabilities: boolean; no_new_privileges: boolean;
  verification_ready: boolean; verification_error: string; verified_at: string; available: boolean; weakened_protections: string[];
};
export type MemorySettings = { max_ledger_bytes: number; compaction_summary_max_words: number; memory_context_token_budget: number };
export type SystemOneSettings = {
  enabled: boolean; api_url: string; model: string; has_api_key: boolean;
  yes_threshold: number; no_threshold: number; route_confidence_threshold: number;
  tool_selection_threshold: number; act_route_confidence_threshold: number;
  check_completion_threshold: number; task_admission_threshold: number;
  validated_at: string; validation_error: string; updated_at: string;
};
export type VerificationState = { ready: boolean; verified_at: string; error: string; preview: string };
export type MediaToolsSettings = {
  platform: string; say_available: boolean;
  tts: { enabled: boolean; model_id: string; device_map: string; dtype: string; language: string; speaker: string; instruct: string; attn_implementation: string; local_files_only: boolean; available: boolean; verification: VerificationState };
  stt: { enabled: boolean; executable_path: string; model: string; default_language: string; available: boolean; verification: VerificationState };
};

export type CommittedEffect = {
  kind: "scheduled_task_cancelled";
  schedule_id: string;
  name: string;
  execution_may_have_started: boolean;
};

export type OutlookInboxStatus = "complete" | "inbox_access_required" | "account_ambiguous" | "paused"
  | "refresh_required" | "reconnect_required" | "provider_denied" | "provider_busy" | "read_unavailable";
export type OutlookIndependentFindings = {
  gmail?: { status: "complete"; count: number; unit: "messages" | "threads"; observed_at: string }
    | { status: "unavailable" };
  settings?: { status: "complete"; integrations: { provider: string; count: number }[] }
    | { status: "unavailable" };
};
export type OutlookInboxResult = {
  count: number; observed_at: string; timezone: string; locale?: string;
  independent_findings?: OutlookIndependentFindings;
  question?: string;
};
export type OutlookInboxOutcome = { status: "complete"; result: OutlookInboxResult }
  | { status: Exclude<OutlookInboxStatus, "complete"> };

export type McpSetupDraft = { endpoint: string; display_name: string };

export type ChatMessage = {
  id: string;
  role: "user" | "assistant" | "system";
  content: string;
  created_at?: string;
  source?: string;
  project_id?: string;
  sequence?: number;
  failure_code?: string;
  failure_recovery?: unknown;
  schedule_failure?: unknown;
  schedule_reply_to?: unknown;
  action_recovery?: "check_device_state";
  committed_effect?: CommittedEffect;
  private_reply_owner?: string;
  private_reply_plain_text?: boolean;
  private_reply_surface?: A2uiSurface;
  private_card_companion?: string;
  private_outlook_inbox?: OutlookInboxOutcome;
  private_mcp_setup_draft?: McpSetupDraft;
  integration_diagnostic?: IntegrationDiagnostic;
};
