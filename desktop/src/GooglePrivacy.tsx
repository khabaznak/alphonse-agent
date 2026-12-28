import "./googlePrivacy.css";

export function GooglePrivacy({ dreaming = false }: { dreaming?: boolean }) {
  return <div className="google-privacy">
    <details>
      <summary>Your information, your control</summary>
      <p>Alphonse is open source and acts on your behalf. You keep your rights to your information.
        Your Desktop conversation history lives on this computer. Changing AI providers keeps that history here.</p>
      <p>When you ask for a Gmail summary in Conversation, matching excerpts go to your configured AI model.
        A cloud provider processes them under its own privacy and retention policies.
        Revoking access stops future reads under that permission. It doesn’t erase existing conversations or copies already sent.</p>
      <p>Manage read access in Settings → Integrations. In Settings → Dreaming, choose sources for each schedule,
        save and approve in Conversation. To stop scheduled checks, clear the source and save.</p>
      <p>Only you see private Google suggestions. Dismiss them to clear them now.
        They expire after 24 hours and clear on the next check or when Alphonse restarts.</p>
      <strong>Unavailable for Google Dreaming</strong>
      <label><input type="checkbox" disabled />Cloud analysis of Google data during Dreaming</label>
      <label><input type="checkbox" disabled />Save Google insights as lasting memories</label>
    </details>
    <p>{dreaming
      ? "Your configured AI provider receives selected Desktop messages and memories to plan reviews. Results from these scheduled Google checks stay on this Mac."
      : "Your Desktop history is stored locally. AI requests can send information to your provider. Connecting alone doesn’t start Dreaming."}</p>
  </div>;
}

export function GoogleGrantNotice() {
  return <p>Cloud AI requests follow your provider’s privacy and retention policies.
    Revoke access in Integrations to stop future reads under this permission.
    Earlier conversations and data already sent can remain.
    Alphonse follows the <a href="https://developers.google.com/terms/api-services-user-data-policy" target="_blank" rel="noreferrer">Google API Services User Data Policy</a>, including Limited Use.</p>;
}
