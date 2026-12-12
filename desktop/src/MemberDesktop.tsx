import { invoke } from "@tauri-apps/api/core";
import { useEffect, useRef, useState, type FormEvent } from "react";
import { PreferencesSettings } from "./HouseholdPeopleSettings";
import { preferenceClient } from "./householdContextApi";
import "./memberAccess.css";

type Session = { login: string; user: string; display_name: string; session: string; expires_at: string };

export function MemberDesktop({ onLocal }: { onLocal: () => void }) {
  const [login, setLogin] = useState("");
  const [session, setSession] = useState<Session>();
  const [joining, setJoining] = useState(false);
  const [error, setError] = useState("");

  async function join(event: FormEvent) {
    event.preventDefault();
    if (joining || !login.trim()) return;
    setJoining(true);
    setError("");
    try {
      const account = await invoke<Omit<Session, "login">>("member_request", {
        login: login.trim(), method: "member_open", params: {},
      });
      if (!account.user || !account.session || !(Date.parse(account.expires_at) > Date.now())) throw new Error();
      setSession({ ...account, login: login.trim() });
      setLogin("");
    } catch {
      setError("Member access is unavailable. Check the administrator’s Mac account name and ask them to confirm access in People.");
    } finally {
      setJoining(false);
    }
  }

  return <main className="member-desktop">
    {session ? <MemberWorkspace key={session.session} account={session} onEnd={message => {
      setSession(undefined);
      setError(message);
    }}/> : <section className="household-people-settings member-join">
      <form className="household-people-card household-preferences-card member-access" onSubmit={join}>
        <img src="/alphonse-mascot.png" alt="Alphonse" width={72} height={72}/>
        <h1>Join a household</h1>
        <p>Use your own private login on this Mac. The household administrator needs to grant you access in Settings → People and keep Alphonse running.</p>
        <label>Administrator’s Mac account name
          <input autoFocus required autoComplete="off" spellCheck={false} value={login} disabled={joining} onChange={event => setLogin(event.target.value)}/>
        </label>
        <p>Enter only the account name the administrator gave you. No password is needed.</p>
        {error && <p role="alert">{error}</p>}
        <div className="household-people-actions">
          <button type="submit" className="household-people-primary" disabled={joining || !login.trim()}>{joining ? "Connecting…" : "Connect"}</button>
          <button type="button" disabled={joining} onClick={onLocal}>Return to local setup</button>
        </div>
      </form>
    </section>}
  </main>;
}

function MemberWorkspace({ account, onEnd }: { account: Session; onEnd: (message: string) => void }) {
  const { login, user, session, display_name, expires_at } = account;
  const expires = Date.parse(expires_at);
  const active = useRef(true);
  const [prompt, setPrompt] = useState("");
  const [answer, setAnswer] = useState("");
  const [asking, setAsking] = useState(false);
  const [error, setError] = useState("");
  const [checking, setChecking] = useState(false);
  const question = useRef<HTMLTextAreaElement>(null);

  function end(message = "") {
    if (!active.current) return;
    active.current = false;
    onEnd(message);
    void invoke("member_request", { login, method: "member_close", params: { user, session } }).catch(() => {});
  }

  function disconnect() {
    end("Your session ended. Reconnect to check your access.");
  }

  // The native command authenticates the host. Each operation also needs the
  // specific member session. A stale result cannot populate the next workspace.
  async function request<T>(method: "member_ask" | "member_context" | "member_status", values = {}): Promise<T> {
    try {
      if (!active.current || Date.now() >= expires) throw new Error();
      const result = await invoke<T>("member_request", { login, method, params: { ...values, user, session } });
      if (!active.current || Date.now() >= expires) throw new Error();
      return result;
    } catch (cause) {
      const reason = cause instanceof Error ? cause.message : String(cause);
      if (reason !== "household_context_revision_conflict" && reason !== "member_answer_unavailable") disconnect();
      throw new Error(reason);
    }
  }

  useEffect(() => {
    active.current = true;
    question.current?.focus();
    let verifying = false;
    async function verify() {
      if (verifying || document.hidden) return;
      verifying = true;
      try {
        const result = await request<{status: string}>("member_status");
        if (result.status !== "active") disconnect();
        else setChecking(false);
      } catch {
        disconnect();
      } finally {
        verifying = false;
      }
    }
    const visibility = () => {
      setChecking(true);
      if (!document.hidden) void verify();
    };
    document.addEventListener("visibilitychange", visibility);
    window.addEventListener("focus", verify);
    const timer = window.setTimeout(disconnect, expires - Date.now());
    const watch = window.setInterval(verify, 5000);
    return () => {
      active.current = false;
      document.removeEventListener("visibilitychange", visibility);
      window.removeEventListener("focus", verify);
      window.clearTimeout(timer);
      window.clearInterval(watch);
    };
  }, []);

  async function ask(event: FormEvent) {
    event.preventDefault();
    if (!prompt.trim() || asking) return;
    setError("");
    setAnswer("");
    setAsking(true);
    try {
      const response = await request<{answer: string}>("member_ask", { prompt: prompt.trim() });
      if (!response.answer?.trim()) throw new Error();
      setAnswer(response.answer);
    } catch {
      setError("Alphonse couldn’t answer this time. Your question is still here. Try again.");
    } finally {
      setAsking(false);
    }
  }

  return <>
    {checking && <p role="status">Checking member access…</p>}
    <div hidden={checking}>
      <section className="household-people-settings member-workspace">
        <header className="household-people-toolbar">
          <div><p className="eyebrow">Alphonse · Household member</p>
            <h1>{display_name}</h1>
            <p>Access ends {new Date(expires).toLocaleString()} or when the administrator stops sharing.</p>
          </div>
          <button type="button" onClick={() => end()}>Sign out</button>
        </header>
        <form className="household-people-card household-preferences-card member-access" onSubmit={ask}>
          <h2>Ask Alphonse</h2>
          <p>Ask about the shared household profile. Each question stands alone. This view can’t send messages or use the administrator’s tools.</p>
          <label>Your question<textarea ref={question} rows={3} required value={prompt} disabled={asking} onChange={event => {
            setPrompt(event.target.value);
            setError("");
            setAnswer("");
          }}/></label>
          <button type="submit" className="household-people-primary" disabled={!prompt.trim() || asking}>Ask Alphonse</button>
          <div role="status" className="member-answer">{asking ? "Checking household information…" : answer}</div>
          {error && <p role="alert">{error}</p>}
        </form>
        <h2>My preferences</h2>
        <PreferencesSettings client={preferenceClient((action, values) => request("member_context", { action, ...values }))}/>
      </section>
    </div>
  </>;
}
