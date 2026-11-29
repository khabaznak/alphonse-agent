import type { McpSetupDraft } from "./types";

export function decodeMcpSetupDraft(value: unknown): McpSetupDraft | undefined {
  if (!value || typeof value !== "object" || Array.isArray(value)) return;
  const { endpoint, display_name } = value as Record<string, unknown>;
  if (typeof endpoint !== "string" || endpoint.length > 512
      || typeof display_name !== "string" || !display_name.trim() || display_name.length > 50) return;
  try {
    const url = new URL(endpoint);
    if ((url.protocol !== "http:" && url.protocol !== "https:") || !url.hostname
        || url.username || url.password || url.hash || url.search) return;
    return { endpoint, display_name };
  } catch {
    return;
  }
}
