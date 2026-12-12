import { Check, ChevronRight, History, Link2, Plus, X } from "lucide-react";
import { useEffect, useId, useLayoutEffect, useRef, useState, type FormEvent, type ReactNode } from "react";
import {
  INTERACTION_DEFAULTS_MAX_BYTES,
  previewHouseholdRecovery,
  readHouseholdAvailability,
  readHouseholdProfile,
  saveHouseholdProfile,
  type ContextRecord,
  type HouseholdPerson,
  type HouseholdProfile,
  type HouseholdRelationship,
  type RecoveryPreview,
  type RecoverySource,
} from "./householdContextApi";
import "./householdProfileSettings.css";

const emptyProfile: HouseholdProfile = { interaction_defaults: "", notes: [], people: [], relationships: [] };
const sectionNames = {
  interaction_defaults: "Shared guidance",
  notes: "Household notes",
  relationships: "Relationships",
} as const;
type EditableSection = keyof typeof sectionNames;
const sections = Object.keys(sectionNames) as EditableSection[];

type ProfileRecord = ContextRecord<HouseholdProfile>;
type Notice = "save-error" | "profile-conflict" | "source-conflict" | "saved";
type Availability = "verified" | "unverified" | "unavailable";
type Modal = { kind: "recovery"; preview: RecoveryPreview }
  | { kind: "relationship"; value?: HouseholdRelationship }
  | { kind: "compare"; current: ProfileRecord };

const same = (first: unknown, second: unknown) => JSON.stringify(first) === JSON.stringify(second);
const sourceOrigin = (source: RecoverySource) => source.origin === "workspace" ? "Workspace copy" : "Earlier copy";
const sourceNames: Record<string, string> = {
  "GlobalContext.md": "Household profile",
  "CoreContext.md": "Core guidance",
  "Philosophy.md": "Shared philosophy",
};
const sourceName = (name: string) => sourceNames[name] ?? name;
const sourceTitle = (source: RecoverySource) => `${sourceName(source.name)} · ${sourceOrigin(source)}`;

function errorCode(error: unknown) {
  if (error && typeof error === "object" && "code" in error && typeof error.code === "string") return error.code;
  return error instanceof Error ? error.message : typeof error === "string" ? error : "";
}

function relationshipText(relationship: HouseholdRelationship, people: HouseholdPerson[]) {
  const subject = people.find(person => person.person_id === relationship.subject_person_id)?.name ?? "Person unavailable";
  const object = people.find(person => person.person_id === relationship.object_person_id)?.name ?? "Person unavailable";
  return `${object} is ${relationship.label} of ${subject}`;
}

function ProfileDialog({ title, description, onClose, children }: {
  title: string;
  description: string;
  onClose: () => void;
  children: ReactNode;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const heading = useRef<HTMLHeadingElement>(null);
  const id = useId();

  useLayoutEffect(() => {
    const frame = dialog.current;
    if (!frame) return;
    const opener = document.activeElement;
    if (!frame.open) {
      if (typeof frame.showModal === "function") frame.showModal();
      else frame.setAttribute("open", "");
    }
    heading.current?.focus();
    return () => {
      if (frame.open) frame.close?.();
      if (opener instanceof HTMLElement && opener.isConnected) opener.focus();
    };
  }, []);

  return <dialog ref={dialog} className="household-profile-dialog" aria-labelledby={id} aria-describedby={`${id}-description`}
    onCancel={event => { event.preventDefault(); onClose(); }}>
    <header className="household-profile-dialog-heading">
      <div><h2 id={id} tabIndex={-1} ref={heading}>{title}</h2><p id={`${id}-description`}>{description}</p></div>
      <button type="button" className="household-profile-icon-button" aria-label="Close dialog" onClick={onClose}><X size={19} aria-hidden="true" /></button>
    </header>
    {children}
  </dialog>;
}

function RecoveryDialog({ preview, profile, onClose, onApply }: {
  preview: RecoveryPreview;
  profile: HouseholdProfile;
  onClose: () => void;
  onApply: (sources: RecoverySource[]) => void;
}) {
  const [selected, setSelected] = useState<number[]>([]);
  return <ProfileDialog title="Review earlier profile"
    description="Choose what to copy into household notes. Your current settings and the originals are kept until you decide what to save." onClose={onClose}>
    <form className="household-profile-dialog-fields" onSubmit={event => { event.preventDefault(); onApply(selected.map(index => preview.sources[index])); }}>
      {preview.conflicts.length > 0 && <p className="household-profile-inline-warning">
        The Workspace and earlier copies differ for {preview.conflicts.map(sourceName).join(", ")}. Review each copy before selecting it.
      </p>}
      <details className="household-profile-current">
        <summary>Current household notes</summary>
        {profile.notes.length ? profile.notes.map((note, index) => <section key={index}>
          <h3>{note.title}</h3><pre>{note.content || "No text entered"}</pre>
        </section>) : <p>No notes entered.</p>}
      </details>
      <fieldset className="household-profile-fieldset">
        <legend>Earlier material</legend>
        {preview.sources.map((source, index) => <section className="household-profile-source" key={`${source.origin}-${source.name}`}>
          <h3>{sourceTitle(source)}</h3>
          {source.status === "populated" && source.content !== null ? <>
            <pre tabIndex={0} aria-label={sourceTitle(source)}>{source.content}</pre>
            <label><input type="checkbox" checked={selected.includes(index)} onChange={event => {
              const checked = event.target.checked;
              setSelected(previous => checked ? [...previous, index] : previous.filter(item => item !== index));
            }} /> Copy into household notes</label>
          </> : <p>{source.status === "stock" ? "Default template" : source.status === "missing" ? "No copy found" : "Copy unavailable"}</p>}
        </section>)}
      </fieldset>
      <div className="household-profile-actions">
        <button type="button" onClick={onClose}>Cancel</button>
        <button className="household-profile-primary" type="submit" disabled={selected.length === 0}>Apply to draft</button>
      </div>
    </form>
  </ProfileDialog>;
}

function RelationshipDialog({ value, people, onClose, onApply, onRemove }: {
  value?: HouseholdRelationship;
  people: HouseholdPerson[];
  onClose: () => void;
  onApply: (relationship: HouseholdRelationship) => void;
  onRemove: (id: string) => void;
}) {
  const [object, setObject] = useState(value?.object_person_id ?? "");
  const [subject, setSubject] = useState(value?.subject_person_id ?? "");
  const [label, setLabel] = useState(value?.label ?? "");
  const [invalid, setInvalid] = useState(false);
  const errorId = useId();

  function apply(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!object || !subject || object === subject || !label.trim()) {
      setInvalid(true);
      return;
    }
    onApply({
      relationship_id: value?.relationship_id ?? crypto.randomUUID(),
      object_person_id: object,
      subject_person_id: subject,
      label: label.trim(),
    });
  }

  const options = people.map(person => <option key={person.person_id} value={person.person_id}>{person.name}</option>);
  return <ProfileDialog title={value ? "Edit relationship" : "Add a relationship"}
    description="Describe the first person’s relationship to the second person." onClose={onClose}>
    <form className="household-profile-dialog-fields" onSubmit={apply} noValidate>
      <label>Person<select value={object} onChange={event => setObject(event.target.value)} aria-describedby={invalid ? errorId : undefined}>
        <option value="">Choose a person</option>{options}
      </select></label>
      <div className="household-profile-relationship-fields">
        <label>Is<input value={label} onChange={event => setLabel(event.target.value)} placeholder="a relative" aria-describedby={invalid ? errorId : undefined} /></label>
        <label>Of<select value={subject} onChange={event => setSubject(event.target.value)} aria-describedby={invalid ? errorId : undefined}>
          <option value="">Choose a person</option>{options}
        </select></label>
      </div>
      {invalid && <p id={errorId} className="household-profile-field-error" role="alert">Choose two different people and enter a relationship.</p>}
      <div className="household-profile-actions">
        {value && <button className="household-profile-remove" type="button" onClick={() => onRemove(value.relationship_id)}>Remove from draft</button>}
        <button type="button" onClick={onClose}>Cancel</button>
        <button className="household-profile-primary" type="submit">Apply to draft</button>
      </div>
    </form>
  </ProfileDialog>;
}

function sectionText(profile: HouseholdProfile, section: EditableSection) {
  if (section === "interaction_defaults") return profile.interaction_defaults;
  if (section === "notes") return profile.notes.map(note => `${note.title}\n${note.content}`).join("\n\n");
  return profile.relationships.map(relationship => relationshipText(relationship, profile.people)).join("\n");
}

function reviewChangedSections(base: HouseholdProfile, draft: HouseholdProfile, current: HouseholdProfile) {
  return sections.filter(section =>
    !same(base[section], draft[section]) && !same(base[section], current[section]) && !same(draft[section], current[section]));
}

function CompareDialog({ base, draft, current, onClose, onApply }: {
  base: HouseholdProfile;
  draft: HouseholdProfile;
  current: HouseholdProfile;
  onClose: () => void;
  onApply: (profile: HouseholdProfile) => void;
}) {
  const conflicts = reviewChangedSections(base, draft, current);
  const [selections, setSelections] = useState<Partial<Record<EditableSection, "draft" | "current">>>({});
  const personIds = new Set(current.people.map(person => person.person_id));
  const fromDraft = (section: EditableSection) => !same(base[section], draft[section]) &&
    (!conflicts.includes(section) || selections[section] === "draft");
  const orphanedDraft = fromDraft("relationships") && draft.relationships.some(relationship =>
    !personIds.has(relationship.subject_person_id) || !personIds.has(relationship.object_person_id));

  function apply(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const merged = {
      people: current.people,
      interaction_defaults: fromDraft("interaction_defaults") ? draft.interaction_defaults : current.interaction_defaults,
      notes: fromDraft("notes") ? draft.notes : current.notes,
      relationships: fromDraft("relationships") ? draft.relationships : current.relationships,
    };
    onApply(merged);
  }

  return <ProfileDialog title="Review current settings"
    description="The saved profile changed while you were editing. Choose which version to keep for sections with competing changes." onClose={onClose}>
    <form className="household-profile-dialog-fields" onSubmit={apply}>
      {conflicts.length === 0 && <p>Your edits can be combined with the latest profile. Review and save the combined draft.</p>}
      {conflicts.map(section => <fieldset className="household-profile-fieldset" key={section}>
        <legend>{sectionNames[section]}</legend>
        <div className="household-profile-comparison">
          {(["current", "draft"] as const).map(version => <label key={version} className="household-profile-source">
            <span><input type="radio" name={section} checked={selections[section] === version}
              onChange={() => setSelections(previous => ({ ...previous, [section]: version }))} />
              {version === "current" ? "Keep current" : "Keep my edits"}</span>
            <pre>{sectionText(version === "current" ? current : draft, section) || "No entry"}</pre>
          </label>)}
        </div>
      </fieldset>)}
      {orphanedDraft && <p role="status" className="household-profile-inline-warning">
        A person in a draft relationship is no longer listed. Update that relationship in the draft before saving.
      </p>}
      <div className="household-profile-actions">
        <button type="button" onClick={onClose}>Cancel</button>
        <button className="household-profile-primary" type="submit" disabled={conflicts.some(section => !selections[section])}>Apply to draft</button>
      </div>
    </form>
  </ProfileDialog>;
}

export function HouseholdProfileSettings({ user, active = true }: { user: string; active?: boolean }) {
  return <HouseholdProfileEditor key={user} user={user} active={active} />;
}

function HouseholdProfileEditor({ user, active }: { user: string; active: boolean }) {
  const [record, setRecord] = useState<ProfileRecord | null>(null);
  const [draft, setDraft] = useState(emptyProfile);
  const [loadAttempt, setLoadAttempt] = useState(0);
  const [loadFailed, setLoadFailed] = useState(false);
  const [recovery, setRecovery] = useState<RecoveryPreview | null>(null);
  const [recoveryFailed, setRecoveryFailed] = useState(false);
  const [recoveryLoading, setRecoveryLoading] = useState(false);
  const [sourceRevision, setSourceRevision] = useState<string | undefined>();
  const [reviewedRevision, setReviewedRevision] = useState<string | undefined>();
  const [notice, setNotice] = useState<Notice | null>(null);
  const [saving, setSaving] = useState(false);
  const [checking, setChecking] = useState(false);
  const [availability, setAvailability] = useState<{ revision: number; status: Availability }>();
  const [modal, setModal] = useState<Modal | null>(null);
  const [status, setStatus] = useState("");
  const guidance = useRef<HTMLTextAreaElement>(null);
  const asyncDialogOpener = useRef<HTMLButtonElement | null>(null);
  const wasActive = useRef(active);
  const refreshable = useRef(false);
  const formId = useId();
  const notesId = useId();
  const relationshipsId = useId();
  const guidanceSize = new TextEncoder().encode(draft.interaction_defaults).length;
  const exceedsBudget = guidanceSize > INTERACTION_DEFAULTS_MAX_BYTES;
  const changed = record !== null && !same(draft, record.value ?? emptyProfile);
  const peopleIds = new Set(draft.people.map(person => person.person_id));
  const invalidRelationships = draft.relationships.some(relationship =>
    !peopleIds.has(relationship.subject_person_id) || !peopleIds.has(relationship.object_person_id));
  const savedStatus = availability?.revision === record?.revision ? availability?.status : undefined;
  const offeredRecovery = Boolean(recovery?.sources.some(source => source.status === "populated"));
  const needsRecovery = offeredRecovery && (sourceRevision || reviewedRevision !== recovery?.source_revision);
  const busy = saving || checking;

  useEffect(() => {
    let current = true;
    if (!user) return;
    void readHouseholdProfile(user).then(result => {
      if (!current) return;
      setRecord(result);
      setDraft(result.value ?? emptyProfile);
    }).catch(() => { if (current) setLoadFailed(true); });
    void previewHouseholdRecovery(user).then(result => {
      if (current) setRecovery(result);
    }).catch(() => { if (current) setRecoveryFailed(true); });
    return () => { current = false; };
  }, [user, loadAttempt]);

  useLayoutEffect(() => {
    refreshable.current = record !== null && !changed && !sourceRevision && !busy && !modal;
  }, [record, changed, sourceRevision, busy, modal]);

  useEffect(() => {
    const returned = active && !wasActive.current;
    wasActive.current = active;
    if (!user || !returned || !refreshable.current) return;
    let current = true;
    void readHouseholdProfile(user).then(result => {
      if (!current || !refreshable.current) return;
      setRecord(result);
      setDraft(result.value ?? emptyProfile);
    }).catch(() => {
      if (current && refreshable.current) setStatus("Current settings couldn’t refresh. Reopen Household profile to try again.");
    });
    return () => { current = false; };
  }, [active, user]);

  useLayoutEffect(() => {
    const opener = asyncDialogOpener.current;
    if (modal || !opener) return;
    asyncDialogOpener.current = null;
    const target = opener.isConnected && !opener.disabled ? opener : guidance.current;
    target?.focus();
  }, [modal]);

  function retryLoad() {
    setLoadFailed(false);
    setRecoveryFailed(false);
    setLoadAttempt(value => value + 1);
  }

  function edit(next: Partial<HouseholdProfile>) {
    setDraft(previous => ({ ...previous, ...next }));
    setStatus("");
    if (notice === "saved") setNotice(null);
  }

  async function reviewRecovery(opener: HTMLButtonElement) {
    setRecoveryLoading(true);
    setRecoveryFailed(false);
    try {
      const preview = await previewHouseholdRecovery(user);
      setRecovery(preview);
      asyncDialogOpener.current = opener;
      setModal({ kind: "recovery", preview });
    } catch {
      setRecoveryFailed(true);
    } finally {
      setRecoveryLoading(false);
    }
  }

  async function reviewCurrent(opener: HTMLButtonElement) {
    setRecoveryLoading(true);
    try {
      const current = await readHouseholdProfile(user);
      asyncDialogOpener.current = opener;
      setModal({ kind: "compare", current });
    } catch {
      setStatus("The current settings could not be loaded. Your draft is still here.");
    } finally {
      setRecoveryLoading(false);
    }
  }

  async function save(event?: FormEvent<HTMLFormElement>) {
    event?.preventDefault();
    if (busy || !record || (!changed && !sourceRevision)) return;
    if (exceedsBudget) {
      guidance.current?.focus();
      setStatus("Shorten the shared guidance before saving. Your draft is still here.");
      return;
    }
    if (invalidRelationships || notice === "profile-conflict" || notice === "source-conflict") return;
    setSaving(true);
    setNotice(null);
    setStatus("");
    try {
      const saved = await saveHouseholdProfile(user, draft, record.revision, sourceRevision);
      if (saved.status !== "saved" || saved.value === null) throw new Error("household_context_save_unverified");
      setRecord(saved);
      setDraft(saved.value);
      if (sourceRevision) setReviewedRevision(sourceRevision);
      setSourceRevision(undefined);
      setAvailability(undefined);
      setNotice("saved");
    } catch (error) {
      const code = errorCode(error);
      setNotice(code.includes("household_context_sources_changed") ? "source-conflict" :
        code.includes("household_context_revision_conflict") ? "profile-conflict" : "save-error");
    } finally {
      setSaving(false);
    }
  }

  async function checkAvailability() {
    if (busy || !record?.revision || changed || sourceRevision) return;
    const revision = record.revision;
    setChecking(true);
    setStatus("");
    try {
      const result = await readHouseholdAvailability(user, revision);
      setAvailability({ revision, status: result.status });
    } catch {
      setAvailability({ revision, status: "unavailable" });
    } finally {
      setChecking(false);
    }
  }

  function applyRecovery(sources: RecoverySource[], preview: RecoveryPreview) {
    const notes = [...draft.notes];
    for (const source of sources) {
      if (source.status !== "populated" || source.content === null) continue;
      const note = { title: sourceTitle(source), content: source.content };
      if (!notes.some(existing => same(existing, note))) notes.push(note);
    }
    edit({ notes });
    setSourceRevision(preview.source_revision);
    setNotice(null);
    setStatus("Earlier material copied into draft. Save to keep the changes.");
    setModal(null);
  }

  if (!user) return <p role="status">Sign in to manage the household profile.</p>;
  if (!record) return <div className="household-profile">
    {loadFailed ? <div className="household-profile-banner household-profile-error" role="alert">
      <div><strong>Household profile couldn’t load</strong><p>The saved profile may still exist.</p></div>
      <button type="button" onClick={retryLoad}>Retry load</button>
    </div> : <p role="status">Loading household profile…</p>}
  </div>;

  const statusText = changed || sourceRevision ? "Unsaved changes" :
    record.revision === 0 ? "Nothing saved yet" :
    savedStatus === "verified" ? "Saved · Use verified in a conversation" :
    savedStatus === "unverified" ? "Saved · Use in a conversation hasn’t been verified" :
    savedStatus === "unavailable" ? "Saved · Availability check unavailable" : "Saved · Availability not checked";

  const blocked = invalidRelationships || notice === "profile-conflict" || notice === "source-conflict";

  return <div className="household-profile">
    {needsRecovery && notice !== "source-conflict" && <div className="household-profile-banner household-profile-recovery">
      <div className="household-profile-banner-text"><History size={19} aria-hidden="true" /><div>
        <strong>Earlier household profile found</strong><p>Review it alongside the current profile. The originals will be kept.</p>
      </div></div>
      <button type="button" onClick={event => void reviewRecovery(event.currentTarget)} disabled={busy || recoveryLoading}>Review earlier profile</button>
    </div>}
    {!needsRecovery && record.revision === 0 && !changed && !recoveryFailed && <div className="household-profile-banner">
      <div><strong>Start with what matters</strong><p>Add shared guidance, a household note, or a relationship whenever you’re ready.</p></div>
    </div>}
    {recoveryFailed && <div className="household-profile-banner household-profile-error" role="alert">
      <div><strong>Earlier profiles couldn’t be checked</strong><p>Your current profile and any draft edits are still here.</p></div>
      <button type="button" onClick={event => void reviewRecovery(event.currentTarget)} disabled={busy || recoveryLoading}>Retry recovery</button>
    </div>}
    {notice === "save-error" && <div className="household-profile-banner household-profile-error" role="alert">
      <div><strong>Changes couldn’t be saved</strong><p>Your draft is still here.</p></div>
      <button type="button" onClick={() => void save()} disabled={busy}>Retry save</button>
    </div>}
    {notice === "profile-conflict" && <div className="household-profile-banner household-profile-recovery" role="alert">
      <div><strong>Household profile changed elsewhere</strong><p>Review the current settings alongside your draft before saving.</p></div>
      <button type="button" onClick={event => void reviewCurrent(event.currentTarget)} disabled={recoveryLoading}>Review current settings</button>
    </div>}
    {notice === "source-conflict" && <div className="household-profile-banner household-profile-recovery" role="alert">
      <div><strong>Earlier profiles changed since review</strong><p>Review the current copies before saving. Your draft is still here.</p></div>
      <button type="button" onClick={event => void reviewRecovery(event.currentTarget)} disabled={recoveryLoading}>Review earlier profile</button>
    </div>}
    <p className="household-profile-status-message" role="status">{status || (notice === "saved" ? "Profile saved. Conversational use is unverified." : "")}</p>
    <form id={formId} className="household-profile-form" onSubmit={save} noValidate>
      <section className="household-profile-card" aria-labelledby={`${formId}-guidance-title`}>
        <div className="household-profile-card-heading">
          <div><h2 id={`${formId}-guidance-title`}>How Alphonse helps</h2><p>Sharing preferences, everyday tone, and what to ask before doing.</p></div>
          <span className="household-profile-tag">Shared guidance</span>
        </div>
        <label className="household-profile-hidden-label" htmlFor={`${formId}-guidance`}>Shared guidance</label>
        <textarea ref={guidance} id={`${formId}-guidance`} value={draft.interaction_defaults}
          aria-describedby={`${formId}-guidance-help ${formId}-guidance-count${exceedsBudget ? ` ${formId}-guidance-error` : ""}`}
          aria-invalid={exceedsBudget || undefined} disabled={busy} onChange={event => edit({ interaction_defaults: event.target.value })} />
        <div className="household-profile-field-meta">
          <p id={`${formId}-guidance-help`}>Keep this short so it can apply to new conversations.</p>
          <output id={`${formId}-guidance-count`} htmlFor={`${formId}-guidance`}>{guidanceSize} / {INTERACTION_DEFAULTS_MAX_BYTES} bytes</output>
        </div>
        {exceedsBudget && <p className="household-profile-field-error" id={`${formId}-guidance-error`}>Shorten the guidance to {INTERACTION_DEFAULTS_MAX_BYTES} bytes. You can move details into household notes.</p>}
      </section>
      <section className="household-profile-card" aria-labelledby={notesId}>
        <div className="household-profile-card-heading">
          <div><h2 id={notesId}>Household notes</h2><p>Routines, family facts, and details that are useful when a request calls for them.</p></div>
          <span className="household-profile-tag household-profile-tag-neutral">Reference notes</span>
        </div>
        {(draft.notes.length ? draft.notes : [{ title: "Household notes", content: "" }]).map((note, index) => <div className="household-profile-note" key={index}>
          <div className="household-profile-note-heading">
            <label htmlFor={`${notesId}-${index}`} className={note.title === "Household notes" ? "household-profile-hidden-label" : undefined}>{note.title}</label>
            {draft.notes.length > 0 && note.title !== "Household notes" && <button type="button" className="household-profile-remove" disabled={busy}
              aria-label={`Remove note ${note.title}`} onClick={() => edit({ notes: draft.notes.filter((_, position) => position !== index) })}>Remove</button>}
          </div>
          <textarea id={`${notesId}-${index}`} value={note.content} disabled={busy} onChange={event => {
            const next = [...draft.notes];
            const content = event.target.value;
            next[index] = { ...note, content };
            edit({ notes: next });
          }} />
        </div>)}
      </section>
      <section className="household-profile-card" aria-labelledby={relationshipsId}>
        <div className="household-profile-card-heading">
          <div><h2 id={relationshipsId}>Relationships</h2><p>Record how people are related for household lookup.</p></div>
          <button type="button" disabled={busy || draft.people.length < 2} onClick={() => setModal({ kind: "relationship" })}><Plus size={16} aria-hidden="true" /> Add relationship</button>
        </div>
        {draft.relationships.length > 0 ? <ul className="household-profile-relationships">
          {draft.relationships.map(value => <li key={value.relationship_id}><button type="button" disabled={busy} onClick={() => setModal({ kind: "relationship", value })}>
            <Link2 size={16} aria-hidden="true" /><span>{relationshipText(value, draft.people)}</span><ChevronRight size={16} aria-hidden="true" />
          </button></li>)}
        </ul> : <p>{draft.people.length < 2 ? "Add two people in People before recording a relationship." : "No relationships recorded."}</p>}
        {invalidRelationships && <p role="alert" className="household-profile-field-error">Update or remove relationships that refer to people no longer listed before saving.</p>}
      </section>
    </form>
    <footer className="household-profile-footer">
      <div role="status"><span>{savedStatus === "verified" && !changed && !sourceRevision && <Check size={16} aria-hidden="true" />}{statusText}</span>
        {savedStatus === "unverified" && !changed && !sourceRevision && <p>This build cannot verify whether a conversation used this revision.</p>}</div>
      <div className="household-profile-actions">
        {record.revision > 0 && !changed && !sourceRevision && savedStatus !== "verified" && <button type="button" disabled={busy} onClick={() => void checkAvailability()}>
          {checking ? "Checking…" : "Check availability"}
        </button>}
        <button className="household-profile-primary" type="submit" form={formId} disabled={busy || blocked || (!changed && !sourceRevision)}>
          {saving ? "Saving…" : "Save profile"}
        </button>
      </div>
    </footer>
    {modal?.kind === "recovery" && <RecoveryDialog preview={modal.preview} profile={draft} onClose={() => setModal(null)}
      onApply={sources => applyRecovery(sources, modal.preview)} />}
    {modal?.kind === "relationship" && <RelationshipDialog value={modal.value} people={draft.people} onClose={() => setModal(null)}
      onApply={value => {
        edit({ relationships: modal.value ? draft.relationships.map(item => item.relationship_id === value.relationship_id ? value : item) : [...draft.relationships, value] });
        setModal(null);
      }}
      onRemove={id => { edit({ relationships: draft.relationships.filter(item => item.relationship_id !== id) }); setModal(null); }} />}
    {modal?.kind === "compare" && <CompareDialog base={record.value ?? emptyProfile} current={modal.current.value ?? emptyProfile} draft={draft}
      onClose={() => setModal(null)} onApply={profile => {
        setRecord(modal.current);
        setDraft(profile);
        setNotice(null);
        setAvailability(undefined);
        setStatus("Current settings reviewed. Save to keep the combined draft.");
        setModal(null);
      }} />}
  </div>;
}
