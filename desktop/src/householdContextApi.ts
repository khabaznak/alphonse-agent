import { daemonRequest } from "./api";

export const INTERACTION_DEFAULTS_MAX_BYTES = 1024;
export const PREFERENCE_MAX_BYTES = { address_name: 128, language: 64, communication: 512, accessibility: 256 } as const;

export interface ContextRecord<T> {
  status: "missing" | "available" | "saved";
  revision: number;
  value: T | null;
}

export interface HouseholdNote { title: string; content: string }
export interface HouseholdPerson {
  person_id: string;
  name: string;
  kind: "person" | "pet";
  user_id: string | null;
}
export interface HouseholdRelationship {
  relationship_id: string;
  subject_person_id: string;
  label: string;
  object_person_id: string;
}
export interface HouseholdProfile {
  interaction_defaults: string;
  notes: HouseholdNote[];
  people: HouseholdPerson[];
  relationships: HouseholdRelationship[];
}
export interface MemberPreferences {
  address_name: string;
  language: string;
  communication: string;
  accessibility: string;
}
export interface RecoverySource {
  origin: "workspace" | "legacy";
  name: string;
  status: "missing" | "stock" | "populated" | "unavailable";
  content: string | null;
}
export interface RecoveryPreview {
  household_revision: number;
  source_revision: string;
  sources: RecoverySource[];
  conflicts: string[];
}
export type MemberPreferencePreview = Omit<RecoveryPreview, "household_revision"> & { preference_revision: number };

function householdRequest<T>(user: string, action: string, values: Record<string, unknown> = {}): Promise<T> {
  return daemonRequest<T>("desktop_household_context", { action, user, ...values });
}

export function readHouseholdProfile(user: string) {
  return householdRequest<ContextRecord<HouseholdProfile>>(user, "read_profile");
}

export function saveHouseholdProfile(user: string, profile: HouseholdProfile, expectedRevision: number, sourceRevision?: string) {
  return householdRequest<ContextRecord<HouseholdProfile>>(user, "save_profile", {
    profile, expected_revision: expectedRevision, ...(sourceRevision === undefined ? {} : { source_revision: sourceRevision }),
  });
}

export function previewHouseholdRecovery(user: string) {
  return householdRequest<RecoveryPreview>(user, "preview_recovery");
}

export function readHouseholdAvailability(user: string, revision: number) {
  return householdRequest<{ status: "verified" | "unverified" | "unavailable" }>(user, "availability", { revision });
}

type PreferenceRequest = <T>(action: "read_preferences" | "save_preferences" | "preview_preferences", values?: Record<string, unknown>) => Promise<T>;

export function preferenceClient(request: PreferenceRequest) {
  return {
    read: () => request<ContextRecord<MemberPreferences>>("read_preferences"),
    preview: () => request<MemberPreferencePreview>("preview_preferences"),
    save: (preferences: MemberPreferences, expectedRevision: number, sourceRevision?: string) =>
      request<ContextRecord<MemberPreferences>>("save_preferences", {
        preferences, expected_revision: expectedRevision, ...(sourceRevision === undefined ? {} : { source_revision: sourceRevision }),
      }),
  };
}

export function localPreferences(user: string) {
  return preferenceClient((action, values) => householdRequest(user, action, values));
}
