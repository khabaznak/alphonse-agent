import { useEffect, useId, useState } from "react";
import { daemonRequest } from "./api";
import "./memberAccess.css";

type Access = { status: "unavailable" } | { status: "active"; login: string; expires_at: string; owner_login: string };

export function MemberAccessGrant({ owner, member, name }: { owner: string; member: string; name: string }) {
  const reviewId = useId();
  const [access, setAccess] = useState<Access>();
  const [login, setLogin] = useState("");
  const [review, setReview] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [revision, setRevision] = useState(0);
  useEffect(() => {
    let current = true;
    setAccess(undefined);
    setError("");
    void daemonRequest<Access>("desktop_member_access", { user: owner, member, action: "status" }).then(result => {
      if (!current) return;
      if (result.status !== "active" && result.status !== "unavailable") throw new Error();
      setAccess(result);
    }).catch(() => {
      if (current) setError("Member access is unavailable. Check that Alphonse is running and up to date.");
    });
    return () => { current = false; };
  }, [owner, member, revision]);
  useEffect(() => {
    if (access?.status !== "active") return;
    const timer = window.setTimeout(() => setRevision(n => n + 1), Date.parse(access.expires_at) - Date.now());
    return () => window.clearTimeout(timer);
  }, [access]);

  const change = async (action: "grant" | "revoke") => {
    if (busy) return;
    setBusy(true);
    setError("");
    try {
      const result = await daemonRequest<Access>("desktop_member_access", {
        action, user: owner, member, ...(action === "grant" && { login: login.trim() }),
      });
      if (result.status !== (action === "grant" ? "active" : "unavailable")) throw new Error();
      setAccess(result);
      setReview(false);
      setLogin("");
    } catch (cause) {
      if (String(cause).includes("member_private_storage_required")) {
        setError("Member access requires a private database folder. Keep the Alphonse data folder accessible only to your Mac account before granting access.");
      } else {
        setError(action === "grant" ? "Could not confirm access. Check the Mac account name and try again."
          : "Could not confirm revocation. Check the connection and retry.");
      }
      setReview(false);
    } finally {
      setBusy(false);
    }
  };

  return <section className="household-people-card household-preferences-card member-access" aria-label="Desktop access">
    <h3>Desktop access on this Mac</h3>
    {error && <p role="alert">{error}</p>}
    {!access && (error ? <button type="button" onClick={() => setRevision(n => n + 1)}>Retry access check</button>
      : <p role="status">Checking access…</p>)}
    {access?.status === "active" && <>
      <p role="status"><strong>{access.login}</strong> can connect as {name} until {new Date(access.expires_at).toLocaleString()} or until Alphonse restarts.</p>
      <p>Keep Alphonse running. In their own Mac account, have them choose <strong>Join a household</strong> and enter <strong>{access.owner_login}</strong> as the administrator’s account name.</p>
      <button type="button" disabled={busy} onClick={() => void change("revoke")}>Revoke access</button>
    </>}
    {access?.status === "unavailable" && <>
      <p role="status">Access is off. Only use a separate, private Mac account. Keep the household workspace private.</p>
      <p>This lets {name} edit their own preferences and ask about shared household information using your configured model for up to eight hours.</p>
      {review ? <>
        <p id={reviewId}>Allow anyone signed in as <strong>{login.trim()}</strong> on this Mac to use the Alphonse account <strong>{name}</strong>?</p>
        <div className="household-people-actions">
          <button type="button" autoFocus aria-describedby={reviewId} disabled={busy} onClick={() => setReview(false)}>Go back</button>
          <button type="button" disabled={busy} className="household-people-primary" onClick={() => void change("grant")}>Grant access</button>
        </div>
      </> : <form onSubmit={event => { event.preventDefault(); if (login.trim()) setReview(true); }}>
        <label>Member’s Mac account name<input autoFocus={Boolean(login)} autoComplete="off" required value={login} onChange={event => setLogin(event.target.value)}/></label>
        <button type="submit" disabled={busy || !login.trim()}>Review access</button>
      </form>}
    </>}
  </section>;
}
