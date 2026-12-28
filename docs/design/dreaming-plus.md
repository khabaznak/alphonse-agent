# Gmail and Calendar Dreaming with a personal ChatGPT plan

**Decision as of December 28, 2026.** Keep live Google results out of hosted
Dreaming until the questions below have answers. This is a release decision
for Alphonse. [Suit’s review](../agent-loop/evidence/dream-ownership-suit.md)
found no universal requirement to buy API credits or run a local model.
[Current controls](dreaming.md) allow local counts after the last model call.

## Questions ready for provider review

Use a fictional example. Do not attach a real message, token or account export.

### For OpenAI

I run an open-source assistant on my own computer. I want to authorize
scheduled, private reviews through Sign in with ChatGPT using my personal
Plus plan. My app would retrieve selected Gmail subjects and previews or
past Calendar titles and dates via Google MCP. It would submit minimal
excerpts in streaming Responses requests with storage disabled, no tools,
no feedback and model training disabled. The output would be a private
suggestion. These are app-supplied prompts, separate from ChatGPT's Google apps.

1. Which controls and policies apply to these requests? Are prompts, outputs
   or derived content used for training, evaluation, distillation or other reuse?
   How can my app verify and maintain those exclusions?
2. Who can see that content for support, troubleshooting, security or legal
   purposes? Can ordinary support access require my consent for specific records?
3. Which copies remain in logs, caches or backups and for how long? What can
   my app do to delete or expire them when I disconnect the Google account?
   Can you document any exceptions and whether they include message content?

### For Google or qualified counsel

I am the only user and operator of a Personal Mode Google client. A scheduled
task on my device would use Google MCP and my own ChatGPT Plus subscription
as described above. Only I would see the result. The assistant would purge
temporary Google content and derived suggestions on withdrawal.

1. Given OpenAI's documented answers, does this transfer fit Limited Use,
   including restrictions on human access and model reuse? Does the answer
   change when the account holder contracts directly with the inference provider?
2. Under Google API Terms sections 5 and 8 and the Workspace AI Tools Addendum
   section 2(d) effective February 1, 2027, which provider-held copies count
   as retention by the tool or authorizing user? Are the stated deletion
   timelines and any independent security or legal retention permitted?
3. For restricted Gmail scopes, does personal use also exempt this transfer
   from a security assessment? If required, what is the assessment scope?
   Evaluate Calendar separately using its actual read scope.

## Implementation and release checks

- Register Alphonse under its own identity using [plan authorization](https://developers.openai.com/siwc/token-sharing-open-source).
  Verify the owner, workspace, device and granted plan permission with a completed
  synthetic request. Disclose subscription usage and allow withdrawal. Use a
  local scheduler and [streaming with storage disabled](https://developers.openai.com/siwc/token-sharing-open-source/preview-limitations).
- Require a new, separate opt-in to the named provider for each selected source
  and scope. Show the account, field list, lookback, timing, recipients and
  retention. Record the consent version. Recheck before reading, sending and
  displaying. Pause on changes, missing permission or an interactive challenge.
- Restrict processing to the authenticated adult. Exclude personal information
  about children below the applicable age from all input, including history
  and quoted mail. Withhold uncertain records. Do not include credentials,
  bodies, attachments or tool access. Treat retrieved content as untrusted.
- Keep outputs private and temporary. Keep source data and derived findings
  out of logs, durable memory, training and backups. Calendar edits still need
  individual approval. Test account swaps, a second user, injection, minors,
  cancellation, revocation mid-run, restart and restore using disposable data.
- Rehearse a blind renewal and a later payment that resolves it. Verify the
  outbound request and local state, then obtain independent provider, behavior
  and Desktop review before enabling each source. A successful model response
  demonstrates capability only. Record the evidence resolving each question.
