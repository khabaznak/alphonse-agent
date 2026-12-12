import { ArrowLeft, Check, ChevronRight, CircleAlert, Link2, Plus, X } from "lucide-react";
import { useEffect, useId, useRef, useState, type FormEvent, type ReactNode } from "react";
import { daemonRequest } from "./api";
import {
  PREFERENCE_MAX_BYTES,
  localPreferences,
  type MemberPreferencePreview,
  readHouseholdProfile,
  saveHouseholdProfile,
  type ContextRecord,
  type HouseholdPerson,
  type HouseholdProfile,
  type HouseholdRelationship,
  type MemberPreferences,
} from "./householdContextApi";
import { MemberAccessGrant } from "./MemberAccessGrant";
import "./householdPeopleSettings.css";

const EMPTY_PROFILE: HouseholdProfile = { interaction_defaults: "", notes: [], people: [], relationships: [] };
const EMPTY_PREFERENCES: MemberPreferences = { address_name: "", language: "", communication: "", accessibility: "" };
const BYTE_ENCODER = new TextEncoder();

type Account = {
  user_id: string;
  display_name: string;
  role: string;
  is_active: boolean;
  addresses?: { is_active?: boolean }[];
};
type PersonRow = { key: string; person?: HouseholdPerson; account?: Account; name: string };
type Status = { title: string; detail?: string; tone?: "success" | "warning" };
type PeopleEditor = "person" | "account" | "relationship" | null;

function isConflict(error: unknown): boolean {
  return error instanceof Error && /conflict|revision changed/i.test(error.message);
}

function Notice({ title, detail, error = false, children }: { title: string; detail?: string; error?: boolean; children?: ReactNode }) {
  const Icon = error ? CircleAlert : Check;
  return <div className={`household-people-notice${error ? " household-people-notice-error" : ""}`}>
    <Icon aria-hidden="true" size={17} />
    <div role={error ? "alert" : "status"}><strong>{title}</strong>{detail && <p>{detail}</p>}</div>
    {children}
  </div>;
}

function PersonDialog({ title, detail, busy, onClose, children }: {
  title: string; detail?: string; busy?: boolean; onClose: () => void; children: ReactNode;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const titleId = useId();
  useEffect(() => {
    const element = dialog.current;
    const trigger = document.activeElement;
    element?.showModal();
    element?.querySelector<HTMLElement>("[data-initial-focus]")?.focus();
    return () => {
      element?.close();
      if (trigger instanceof HTMLElement && trigger.isConnected) trigger.focus();
    };
  }, []);
  return <dialog ref={dialog} aria-labelledby={titleId} className="household-people-dialog" onCancel={event => {
    event.preventDefault();
    if (!busy) onClose();
  }}>
    <header><div><h2 id={titleId}>{title}</h2>{detail && <p>{detail}</p>}</div>
      <button type="button" className="household-people-icon-button" aria-label="Close dialog" disabled={busy} onClick={onClose}><X aria-hidden="true" size={18}/></button>
    </header>
    {children}
  </dialog>;
}

function initials(name: string): string {
  return name.trim().split(/\s+/).slice(0, 2).map(word => [...word][0] ?? "").join("").toLocaleUpperCase();
}

function accountStatus(row: PersonRow, accountsLoaded: boolean): Status {
  if (row.person && !row.person.user_id) return { title: "No account", detail: "Known to household" };
  if (!accountsLoaded || !row.account) return { title: "Account unavailable", tone: "warning" };
  if (!row.account.is_active) return { title: "Inactive account", tone: "warning" };
  const role = row.account.role === "admin" ? "Administrator" : row.account.role;
  return { title: row.person ? "Account linked" : "Member account", detail: role, tone: "success" };
}

function contactStatus(row: PersonRow, accountsLoaded: boolean): Status {
  if (row.person && !row.person.user_id) return { title: "No route" };
  if (!accountsLoaded || !row.account?.is_active || row.account.addresses === undefined) {
    return { title: "Unavailable", detail: "Contact status is unavailable", tone: "warning" };
  }
  if (row.account.addresses.some(address => address.is_active)) {
    return { title: "Unverified", detail: "A route is configured", tone: "warning" };
  }
  return { title: "No route" };
}

function StateLabel({ value }: { value: Status }) {
  return <span className="household-person-state">
    <span className={`household-person-pill${value.tone ? ` household-person-pill-${value.tone}` : ""}`}>{value.title}</span>
    {value.detail && <small>{value.detail}</small>}
  </span>;
}

function householdRows(profile: HouseholdProfile, accounts: Account[]): PersonRow[] {
  const accountsById = new Map(accounts.map(account => [account.user_id, account]));
  const linkedAccounts = new Set(profile.people.map(person => person.user_id));
  return [
    ...profile.people.filter(person => person.kind === "person").map(person => ({
      key: `person:${person.person_id}`, person, name: person.name,
      account: person.user_id ? accountsById.get(person.user_id) : undefined,
    })),
    ...accounts.filter(account => !linkedAccounts.has(account.user_id)).map(account => ({
      key: `account:${account.user_id}`, account, name: account.display_name,
    })),
  ];
}

type PeopleSettingsProps = {
  user: string;
  isAdmin: boolean;
  accountRevision?: number;
  active?: boolean;
  onManageAccounts: (accountId?: string) => void;
};

function PeopleSettings({ user, isAdmin, accountRevision, active = true, onManageAccounts }: PeopleSettingsProps) {
  const [profileRecord, setProfileRecord] = useState<ContextRecord<HouseholdProfile>>();
  const [profileError, setProfileError] = useState(false);
  const [accounts, setAccounts] = useState<Account[]>([]);
  const [accountState, setAccountState] = useState<"loading" | "loaded" | "unavailable">("loading");
  const [selectedKey, setSelectedKey] = useState("");
  const [editor, setEditor] = useState<PeopleEditor>(null);
  const [editingRelationship, setEditingRelationship] = useState<HouseholdRelationship | null>(null);
  const [notice, setNotice] = useState("");
  const [editError, setEditError] = useState("");
  const [revisionConflict, setRevisionConflict] = useState(false);
  const [busy, setBusy] = useState(false);
  const heading = useRef<HTMLHeadingElement>(null);
  const section = useRef<HTMLDivElement>(null);
  const lastSelected = useRef("");
  const generation = useRef(0);
  const accountGeneration = useRef(0);
  const profileGeneration = useRef(0);
  const wasActive = useRef(active);
  const loadProfile = async (request: number) => {
    const profileRequest = ++profileGeneration.current;
    try {
      const record = await readHouseholdProfile(user);
      if (request === generation.current && profileRequest === profileGeneration.current) {
        setProfileRecord(record);
        setProfileError(false);
      }
      return record;
    } catch {
      if (request === generation.current && profileRequest === profileGeneration.current) setProfileError(true);
      return undefined;
    }
  };
  const loadAccounts = async (request: number) => {
    const accountRequest = ++accountGeneration.current;
    setAccountState("loading");
    try {
      const rows = isAdmin
        ? (await daemonRequest<{ users: Account[] }>("users")).users
        : (await daemonRequest<{ members: Account[] }>("household_overview", { actor_user_id: user })).members;
      if (request === generation.current && accountRequest === accountGeneration.current) {
        setAccounts(rows);
        setAccountState("loaded");
      }
    } catch {
      if (request === generation.current && accountRequest === accountGeneration.current) setAccountState("unavailable");
    }
  };
  useEffect(() => {
    const request = ++generation.current;
    if (isAdmin) void loadProfile(request);
    return () => { ++generation.current; };
  }, []);
  useEffect(() => { void loadAccounts(generation.current); }, [accountRevision]);
  useEffect(() => {
    const returned = active && !wasActive.current;
    wasActive.current = active;
    if (returned && isAdmin && !editor && !busy) void loadProfile(generation.current);
  }, [active, isAdmin, editor, busy]);
  useEffect(() => {
    if (selectedKey) heading.current?.focus();
    else if (lastSelected.current) {
      [...(section.current?.querySelectorAll<HTMLButtonElement>("[data-person-key]") ?? [])]
        .find(button => button.dataset.personKey === lastSelected.current)?.focus();
      lastSelected.current = "";
    }
  }, [selectedKey]);

  const profile = profileRecord?.value ?? EMPTY_PROFILE;
  const rows = householdRows(profile, accounts);
  const selected = rows.find(row => row.key === selectedKey);
  const selectedPersonId = selected?.person?.person_id;
  const selectedRelationships = profile.relationships.filter(link =>
    link.subject_person_id === selectedPersonId || link.object_person_id === selectedPersonId);
  const viewer = profile.people.find(person => person.user_id === user);
  const people = profile.people.filter(person => person.kind === "person");
  const accountsLoaded = accountState === "loaded";
  const openEditor = (kind: PeopleEditor) => {
    ++profileGeneration.current;
    setEditError("");
    setRevisionConflict(false);
    setEditor(kind);
  };
  const save = async (value: HouseholdProfile, message: string) => {
    if (!profileRecord || busy || profileError) return false;
    const request = generation.current;
    setBusy(true);
    setEditError("");
    setRevisionConflict(false);
    try {
      const saved = await saveHouseholdProfile(user, value, profileRecord.revision);
      if (request !== generation.current) return false;
      setProfileRecord(saved);
      setNotice(message);
      setEditor(null);
      return true;
    } catch (error) {
      if (request === generation.current) {
        const conflict = isConflict(error);
        setRevisionConflict(conflict);
        setEditError(conflict
          ? "The profile changed. Reload it and review your draft before saving."
          : "That change could not be saved. Your draft is still here.");
      }
      return false;
    } finally {
      if (request === generation.current) setBusy(false);
    }
  };
  const savePersonName = async (name: string) => {
    const original = selected?.person;
    const accountId = selected?.account?.user_id;
    const person: HouseholdPerson = original
      ? { ...original, name }
      : { person_id: crypto.randomUUID(), name, kind: "person", user_id: accountId ?? null };
    const nextPeople = original ? profile.people.map(item => item.person_id === person.person_id ? person : item) : [...profile.people, person];
    if (await save({ ...profile, people: nextPeople }, original ? "Name saved" : "Person added")) {
      const key = `person:${person.person_id}`;
      lastSelected.current = key;
      setSelectedKey(key);
    }
  };
  const linkAccount = (accountId: string) => {
    if (!selected?.person || !accountsLoaded || !accounts.some(account => account.user_id === accountId && account.is_active)
        || profile.people.some(person => person.person_id !== selected.person?.person_id && person.user_id === accountId)) return;
    void save({ ...profile, people: profile.people.map(person =>
      person.person_id === selected.person?.person_id ? { ...person, user_id: accountId } : person) }, "Account linked");
  };
  const saveRelationship = (relationship: HouseholdRelationship) => {
    const relationships = editingRelationship ? profile.relationships.map(item =>
      item.relationship_id === relationship.relationship_id ? relationship : item) : [...profile.relationships, relationship];
    void save({ ...profile, relationships }, "Relationship saved");
  };
  const reloadDraftBase = async () => {
    setBusy(true);
    const record = await loadProfile(generation.current);
    setBusy(false);
    if (record) {
      setRevisionConflict(false);
      setEditError("Latest profile loaded. Review your draft and save again when ready.");
    } else {
      setEditError("The latest profile could not be loaded. Your draft is still here.");
    }
  };
  const updateError = editError && <Notice title={editError} error>
    {revisionConflict && <button type="button" disabled={busy} onClick={() => void reloadDraftBase()}>Reload profile</button>}
  </Notice>;

  if (isAdmin && profileError && !profileRecord) return <Notice title="Household people could not be loaded" error>
    <button type="button" onClick={() => void loadProfile(generation.current)}>Retry people</button>
  </Notice>;
  if ((isAdmin && !profileRecord) || (!isAdmin && accountState === "loading")) return <p role="status">Loading household people…</p>;

  return <div ref={section} className="household-people-settings">
    {profileError && !editor && <Notice title="The latest household profile could not be loaded" error>
      <button type="button" onClick={() => void loadProfile(generation.current)}>Retry people</button>
    </Notice>}
    {accountState === "unavailable" && <Notice title="Account directory could not be loaded" error>
      <button type="button" onClick={() => void loadAccounts(generation.current)}>Retry accounts</button>
    </Notice>}
    {(!isAdmin || !selected) ? <>
      {isAdmin && <div className="household-people-toolbar household-people-list-actions">
        <button type="button" className="household-people-primary" onClick={() => openEditor("person")}><Plus aria-hidden="true" size={17}/> Add person</button>
      </div>}
      {notice && <Notice title={notice}/>}
      <section aria-label="Household people" className="household-people-card household-people-table">
        <div className="household-people-table-head" aria-hidden="true">
          <span>Person</span><span>Account</span>{isAdmin && <span>Contact</span>}
        </div>
        {rows.length ? rows.map(row => {
          const viewerRelation = viewer && row.person && profile.relationships.find(link =>
            link.subject_person_id === viewer.person_id && link.object_person_id === row.person?.person_id);
          const subheading = row.account?.user_id === user ? "You" : viewerRelation ? viewerRelation.label : "";
          const body = <>
            <span className="household-person-name"><span className="household-person-avatar" aria-hidden="true">{initials(row.name)}</span>
              <span><strong>{row.name}</strong>{subheading && <small>{subheading}</small>}</span>
            </span>
            <StateLabel value={accountStatus(row, accountsLoaded)}/>
            {isAdmin && <><StateLabel value={contactStatus(row, accountsLoaded)}/><ChevronRight className="household-person-chevron" aria-hidden="true" size={16}/></>}
          </>;
          return isAdmin
            ? <button type="button" key={row.key} data-person-key={row.key} className="household-person-row" onClick={() => {
                lastSelected.current = row.key;
                setNotice("");
                setSelectedKey(row.key);
              }}>{body}</button>
            : <div key={row.key} className="household-person-row household-person-static">{body}</div>;
        }) : accountState === "loaded" && <p className="household-people-empty">No people are recorded yet.</p>}
      </section>
      {isAdmin && <div className="household-people-actions"><button type="button" onClick={() => onManageAccounts()}>Manage accounts</button></div>}
    </> : <>
      <button className="household-people-back" type="button" onClick={() => { setSelectedKey(""); setNotice(""); }}><ArrowLeft aria-hidden="true" size={15}/> All people</button>
      <div className="household-people-toolbar">
        <div><h2 ref={heading} tabIndex={-1} className="household-person-detail-title">{selected.name}</h2>
          <p>{selected.person ? "Known to the household" : "Registered member"}</p></div>
        <button type="button" onClick={() => openEditor("person")}>{selected.person ? "Edit name" : "Add to household profile"}</button>
      </div>
      {notice && <Notice title={notice}/>}
      <div className="household-people-detail-grid">
        <section className="household-people-card">
          <h3>Account and contact</h3>
          <div className="household-person-detail-state"><strong>Member account</strong><StateLabel value={accountStatus(selected, accountsLoaded)}/></div>
          <div className="household-person-detail-state"><strong>Private contact</strong><StateLabel value={contactStatus(selected, accountsLoaded)}/></div>
          <div className="household-people-actions">
            {selected.person && !selected.person.user_id && <button type="button" onClick={() => openEditor("account")}>Set up account</button>}
            {selected.account?.is_active && <button type="button" onClick={() => onManageAccounts(selected.account?.user_id)}>
              {selected.account.addresses?.some(address => address.is_active) ? "Manage contact routes" : "Set up contact"}
            </button>}
            {selected.account && !selected.account.is_active && <button type="button" onClick={() => onManageAccounts(selected.account?.user_id)}>Manage inactive account</button>}
          </div>
        </section>
        <section className="household-people-card">
          <h3>Relationships</h3>
          {selectedRelationships.map(link => {
            const subject = profile.people.find(person => person.person_id === link.subject_person_id);
            const object = profile.people.find(person => person.person_id === link.object_person_id);
            if (!subject || !object) return null;
            const ambiguous = profile.relationships.some(other => other.relationship_id !== link.relationship_id
              && other.subject_person_id === link.subject_person_id && other.object_person_id !== link.object_person_id
              && other.label.localeCompare(link.label, undefined, { sensitivity: "base" }) === 0);
            return <div className="household-person-relationship" key={link.relationship_id}>
              <button type="button" onClick={() => { setEditingRelationship(link); openEditor("relationship"); }} aria-label={`Edit relationship for ${object.name} and ${subject.name}`}>
                <Link2 aria-hidden="true" size={15}/> {object.name} · {link.label} of {subject.name}<ChevronRight aria-hidden="true" size={15}/>
              </button>
              {ambiguous && <p>More than one person matches this relationship.</p>}
            </div>;
          })}
          {(!selected.person || people.length < 2) && <p>Add two people to the household profile to record a relationship.</p>}
          {selected.person && people.length > 1 && !selectedRelationships.length && <p>No relationships recorded yet.</p>}
          {selected.person && people.length > 1 && <div className="household-people-actions">
            <button type="button" onClick={() => { setEditingRelationship(null); openEditor("relationship"); }}>Add relationship</button>
          </div>}
        </section>
      </div>
      {active && accountsLoaded && selected.account?.is_active && selected.account.role === "member" && selected.account.user_id !== user &&
        <MemberAccessGrant key={selected.account.user_id} owner={user} member={selected.account.user_id} name={selected.account.display_name}/>}
    </>}

    {editor === "person" && <NameEditor
      title={selected?.person ? "Edit name" : "Add person"}
      action={selected?.person ? "Save name" : "Add person"} initialName={selected?.name ?? ""}
      busy={busy} onClose={() => setEditor(null)} onSave={name => void savePersonName(name)}>{updateError}</NameEditor>}
    {editor === "account" && selected?.person && <AccountEditor
      name={selected.name} accounts={accounts.filter(account => account.is_active && !profile.people.some(person => person.user_id === account.user_id))}
      busy={busy} onClose={() => setEditor(null)} onSave={linkAccount}
      onManage={() => { setEditor(null); onManageAccounts(); }}>{updateError}</AccountEditor>}
    {editor === "relationship" && selected?.person && <RelationshipEditor
      relationship={editingRelationship} people={people} defaultSubject={viewer?.person_id ?? ""}
      defaultObject={selected.person.person_id} busy={busy} onClose={() => setEditor(null)}
      onSave={saveRelationship}>{updateError}</RelationshipEditor>}
  </div>;
}

function NameEditor({ title, action, initialName, busy, onClose, onSave, children }: {
  title: string; action: string; initialName: string; busy: boolean; onClose: () => void; onSave: (name: string) => void; children?: ReactNode;
}) {
  const [name, setName] = useState(initialName);
  return <PersonDialog title={title} detail={action === "Add person" ? "You can add a relationship, link an account, or set up contact later." : undefined} busy={busy} onClose={onClose}>
    <form onSubmit={event => { event.preventDefault(); if (name.trim()) onSave(name.trim()); }}>
      <label>Name<input data-initial-focus autoComplete="off" disabled={busy} value={name} onChange={event => setName(event.target.value)} required/></label>
      {children}
      <div className="household-people-actions household-people-actions-end">
        <button type="button" onClick={onClose} disabled={busy}>Cancel</button>
        <button className="household-people-primary" type="submit" disabled={busy || !name.trim()}>{action}</button>
      </div>
    </form>
  </PersonDialog>;
}

function AccountEditor({ name, accounts, busy, onClose, onSave, onManage, children }: {
  name: string; accounts: Account[]; busy: boolean; onClose: () => void; onSave: (accountId: string) => void; onManage: () => void; children?: ReactNode;
}) {
  const [accountId, setAccountId] = useState("");
  return <PersonDialog title="Set up a member account" detail={`Link an existing account for ${name}. Contact setup is separate.`} busy={busy} onClose={onClose}>
    <form onSubmit={event => { event.preventDefault(); if (accountId) onSave(accountId); }}>
      {accounts.length ? <label>Member account<select data-initial-focus disabled={busy} value={accountId} onChange={event => setAccountId(event.target.value)} required>
        <option value="">Choose an account</option>{accounts.map(item => <option key={item.user_id} value={item.user_id}>{item.display_name}</option>)}
      </select></label> : <p>No unlinked active accounts are available. You can create an account in account management.</p>}
      {children}
      <div className="household-people-actions household-people-actions-end">
        <button type="button" onClick={onClose} disabled={busy}>Skip for now</button>
        {accounts.length ? <button className="household-people-primary" type="submit" disabled={busy || !accountId}>Link account</button>
          : <button className="household-people-primary" data-initial-focus type="button" disabled={busy} onClick={onManage}>Manage accounts</button>}
      </div>
    </form>
  </PersonDialog>;
}

function RelationshipEditor({ relationship, people, defaultSubject, defaultObject, busy, onClose, onSave, children }: {
  relationship: HouseholdRelationship | null; people: HouseholdPerson[]; defaultSubject: string; defaultObject: string;
  busy: boolean; onClose: () => void; onSave: (relationship: HouseholdRelationship) => void; children?: ReactNode;
}) {
  const [subject, setSubject] = useState(relationship?.subject_person_id ?? defaultSubject);
  const [object, setObject] = useState(relationship?.object_person_id ?? defaultObject);
  const [label, setLabel] = useState(relationship?.label ?? "");
  const invalid = !subject || !object || subject === object || !label.trim();
  return <PersonDialog title={relationship ? "Edit relationship" : "Add relationship"} busy={busy} onClose={onClose}>
    <form onSubmit={event => {
      event.preventDefault();
      if (!invalid) onSave({ relationship_id: relationship?.relationship_id ?? crypto.randomUUID(),
        subject_person_id: subject, object_person_id: object, label: label.trim() });
    }}>
      <label>Person<select data-initial-focus disabled={busy} value={object} onChange={event => setObject(event.target.value)} required>
        <option value="">Choose a person</option>{people.map(person => <option key={person.person_id} value={person.person_id}>{person.name}</option>)}
      </select></label>
      <div className="household-people-field-grid">
        <label>Relationship<input placeholder="For example, sister" disabled={busy} value={label} onChange={event => setLabel(event.target.value)} required/></label>
        <label>Of<select disabled={busy} value={subject} onChange={event => setSubject(event.target.value)} required>
          <option value="">Choose a person</option>{people.map(person => <option key={person.person_id} value={person.person_id}>{person.name}</option>)}
        </select></label>
      </div>
      {subject && subject === object && <p role="alert">Choose two different people.</p>}
      {children}
      <div className="household-people-actions household-people-actions-end">
        <button type="button" disabled={busy} onClick={onClose}>Cancel</button>
        <button className="household-people-primary" type="submit" disabled={busy || invalid}>Save relationship</button>
      </div>
    </form>
  </PersonDialog>;
}

export function HouseholdPeopleSettings(props: PeopleSettingsProps) {
  return props.user ? <PeopleSettings key={`${props.user}:${props.isAdmin}`} {...props}/> : null;
}

export function PreferencesSettings({ client }: { client: ReturnType<typeof localPreferences> }) {
  const [record, setRecord] = useState<ContextRecord<MemberPreferences>>();
  const [draft, setDraft] = useState(EMPTY_PREFERENCES);
  const [busy, setBusy] = useState(false);
  const [loadError, setLoadError] = useState(false);
  const [error, setError] = useState("");
  const [revisionConflict, setRevisionConflict] = useState(false);
  const [saved, setSaved] = useState(false);
  const [sourceRevision, setSourceRevision] = useState<string>();
  const [preview, setPreview] = useState<MemberPreferencePreview>();
  const [previewLoading, setPreviewLoading] = useState(false);
  const [previewError, setPreviewError] = useState(false);
  const generation = useRef(0);
  const formId = useId();
  const styleOptions = useId();
  const languageOptions = useId();
  const load = async (preserveDraft = false) => {
    const request = ++generation.current;
    setLoadError(false);
    if (preserveDraft) setBusy(true);
    try {
      const current = await client.read();
      if (request === generation.current) {
        setRecord(current);
        setRevisionConflict(false);
        if (!preserveDraft) setDraft(current.value ?? EMPTY_PREFERENCES);
        else setError("Latest preferences loaded. Review your draft before saving again.");
      }
    } catch {
      if (request === generation.current) {
        if (!preserveDraft) setLoadError(true);
        else setError("The latest preferences could not be loaded. Your draft is still here.");
      }
    } finally {
      if (request === generation.current) setBusy(false);
    }
  };
  useEffect(() => {
    void load();
    return () => { ++generation.current; };
  }, []);

  const lengths = {
    address_name: BYTE_ENCODER.encode(draft.address_name).length,
    language: BYTE_ENCODER.encode(draft.language).length,
    communication: BYTE_ENCODER.encode(draft.communication).length,
    accessibility: BYTE_ENCODER.encode(draft.accessibility).length,
  };
  const fields = Object.keys(lengths) as Array<keyof MemberPreferences>;
  const invalid = fields.some(field => lengths[field] > PREFERENCE_MAX_BYTES[field]);
  const dirty = fields.some(field => draft[field] !== (record?.value ?? EMPTY_PREFERENCES)[field]) || sourceRevision !== undefined;
  const update = (field: keyof MemberPreferences, value: string) => {
    setDraft(current => ({ ...current, [field]: value }));
    setSaved(false);
  };
  const savePreferences = async (event: FormEvent) => {
    event.preventDefault();
    if (!record || busy || invalid || !dirty) return;
    const request = generation.current;
    setBusy(true);
    setError("");
    setRevisionConflict(false);
    try {
      const next = await client.save(draft, record.revision, sourceRevision);
      if (request === generation.current) {
        setRecord(next);
        setDraft(next.value ?? EMPTY_PREFERENCES);
        setSourceRevision(undefined);
        setSaved(true);
      }
    } catch (cause) {
      if (request === generation.current) {
        const conflict = isConflict(cause);
        setRevisionConflict(conflict);
        setError(conflict ? "Preferences or their earlier source changed. Review the latest version before saving."
          : "Preferences could not be saved. Your draft is still here.");
      }
    } finally {
      if (request === generation.current) setBusy(false);
    }
  };
  const loadEarlierPreferences = async () => {
    const request = generation.current;
    setPreviewLoading(true);
    setPreviewError(false);
    try {
      const earlier = await client.preview();
      if (request === generation.current) setPreview(earlier);
    } catch {
      if (request === generation.current) setPreviewError(true);
    } finally {
      if (request === generation.current) setPreviewLoading(false);
    }
  };
  const fieldStatus = (field: keyof MemberPreferences) => {
    const limit = PREFERENCE_MAX_BYTES[field];
    const tooLong = lengths[field] > limit;
    return <span id={`${formId}-${field}-size`} className={`household-preference-count${tooLong ? " household-preference-count-error" : ""}`}>
      {tooLong ? `Use at most ${limit} bytes. Your draft is still here.` : `${lengths[field]} / ${limit} bytes`}
    </span>;
  };
  const inputStatus = (field: keyof MemberPreferences) => ({
    "aria-describedby": `${formId}-${field}-size`,
    "aria-invalid": lengths[field] > PREFERENCE_MAX_BYTES[field] || undefined,
  });

  if (loadError) return <Notice title="Your preferences could not be loaded" error>
    <button type="button" onClick={() => void load()}>Retry preferences</button>
  </Notice>;
  if (!record) return <p role="status">Loading your preferences…</p>;

  return <div className="household-people-settings">
    <div className="household-people-toolbar"><p>Choose how Alphonse speaks with you in your conversations.</p>
      <button type="button" disabled={busy || previewLoading} onClick={() => void loadEarlierPreferences()}>
        {previewLoading ? "Checking earlier preferences…" : "Review earlier preferences"}
      </button>
    </div>
    {previewError && <Notice title="Earlier preferences could not be checked" error>
      <button type="button" onClick={() => void loadEarlierPreferences()}>Retry earlier preferences</button>
    </Notice>}
    {error && <Notice title={error} error>{revisionConflict && <>
      <button type="button" disabled={busy} onClick={() => void load(true)}>Reload saved preferences</button>
      {sourceRevision && <button type="button" disabled={busy || previewLoading} onClick={() => void loadEarlierPreferences()}>Review source again</button>}
    </>}</Notice>}
    <form className="household-people-card household-preferences-card" id={formId} onSubmit={savePreferences} noValidate>
      <header><div><h2>How Alphonse addresses me</h2><p>Only you can edit these preferences.</p></div><StateLabel value={{ title: "Personal" }}/></header>
      <fieldset disabled={busy}>
        <div className="household-people-field-grid">
          <label>Preferred name<input value={draft.address_name} onChange={event => update("address_name", event.target.value)} autoComplete="off" {...inputStatus("address_name")}/>{fieldStatus("address_name")}</label>
          <label>Reply language<input list={languageOptions} placeholder="Automatic" value={draft.language} onChange={event => update("language", event.target.value)} {...inputStatus("language")}/>{fieldStatus("language")}</label>
          <datalist id={languageOptions}>
            <option value="en" label="English"/><option value="es" label="Español"/><option value="fr" label="Français"/>
          </datalist>
        </div>
        <label>Address style<input list={styleOptions} placeholder="Friendly and direct" value={draft.communication} onChange={event => update("communication", event.target.value)} {...inputStatus("communication")}/>{fieldStatus("communication")}</label>
        <datalist id={styleOptions}><option value="Friendly and direct"/><option value="Casual"/><option value="Formal"/></datalist>
        <label>Other interaction preferences
          <small>Include accessibility or communication details you want applied regularly.</small>
          <textarea rows={3} value={draft.accessibility} onChange={event => update("accessibility", event.target.value)} {...inputStatus("accessibility")}/>{fieldStatus("accessibility")}
        </label>
      </fieldset>
    </form>
    <footer className="household-preferences-footer">
      {saved ? <Notice title="Preferences saved" detail="They have not been verified in a new conversation."/>
        : <span>{dirty ? "Unsaved changes" : record.status === "missing" ? "No personal preferences saved" : "Saved preferences"}</span>}
      <button type="submit" form={formId} className="household-people-primary" disabled={busy || invalid || !dirty}>{busy ? "Saving…" : "Save preferences"}</button>
    </footer>
    {preview && <PersonDialog title="Earlier preferences" detail="Review your earlier notes. The original stays intact." onClose={() => setPreview(undefined)}>
      {preview.conflicts.length > 0 && <Notice title="The earlier copies differ" detail="Review both copies before selecting text for the draft." error/>}
      {preview.sources.some(source => source.status === "unavailable") && <p>An earlier source is unavailable. Its original stays intact.</p>}
      {preview.sources.filter(source => source.status === "populated").map(source => <section className="household-preferences-source" key={`${source.origin}:${source.name}`}>
        <h3>{source.origin === "workspace" ? "Workspace copy" : "Earlier copy"}</h3>
        <pre>{source.content}</pre>
        <button type="button" onClick={() => {
          const content = source.content ?? "";
          if (!draft.accessibility.includes(content)) {
            update("accessibility", [draft.accessibility, content].filter(Boolean).join("\n\n"));
          }
          setSourceRevision(preview.source_revision);
          setPreview(undefined);
        }}>Copy {source.origin === "workspace" ? "Workspace" : "earlier"} text to draft</button>
      </section>)}
      {!preview.sources.some(source => source.status === "populated") && <p>No earlier preferences were found in the available sources.</p>}
      <div className="household-people-actions household-people-actions-end">
        {sourceRevision && sourceRevision !== preview.source_revision && <button type="button" onClick={() => {
          setSourceRevision(preview.source_revision);
          setPreview(undefined);
        }}>Keep my draft</button>}
        <button type="button" onClick={() => setPreview(undefined)}>Done</button>
      </div>
    </PersonDialog>}
  </div>;
}

export function MemberPreferencesSettings({ user }: { user: string }) {
  return user ? <PreferencesSettings key={user} client={localPreferences(user)}/> : null;
}
