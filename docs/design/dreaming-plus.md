# Private Google reviews with a ChatGPT subscription

## Turn on a review

1. In **Settings → Integrations**, check your Gmail Inbox and Calendar read grants.
   Each person controls their own account. This feature is for the Desktop owner.
2. In **Settings → Dreaming**, choose a scope and select Gmail, Google Calendar
   or both. Start with a short lookback. Leave **Analyze Google records with
   Codex** unchecked if you only want local match counts.
3. For analysis, enable the checkbox and save. In **Conversation**, review
   the account labels, model, fields, schedules and time window. Verify that
   [model training is off](https://help.openai.com/en/articles/5722486-how-your-data-is-used-to-improve-model-performance)
   and keep it off. Do not submit feedback on these reviews. Alphonse relies
   on your confirmation. It cannot inspect or change this account preference.
4. Confirm scheduled analysis and approve. Any counts-only and Home Assistant
   scopes have separate confirmations. Changing sources or schedules requires
   fresh approval. A changed account grant, Codex file session, model or time
   zone can pause the review. Review and save again to reauthorize.

To stop, clear analysis or the sources and save, or disable Dreaming and save.
Reapprove only the remaining sources. Dismiss private insights to clear them
sooner. Removing access cannot recall data already transmitted.

## What leaves the computer

For an approved scope Alphonse reads the selected private Inbox and/or past
events on one calendar through Google MCP. It can send subjects, available
message previews, past event titles and dates throughout the selected window
to OpenAI, even when there is no prior lead. Unrelated and sensitive records
can be included. Choose scopes you have authority to share. No separate
message bodies, attachments or event descriptions are requested for analysis.
A provider preview can contain personal details or all of a short message.

The existing signed-in Codex CLI processes a separate read-only request
with the approved Desktop context and those observations. This consumes
subscription usage. The assistant cannot browse for more information from
that request, send mail or edit a calendar. A new approval is required for
each Calendar edit. The reader uses existing per-source evidence budgets.
A clipped preview can hide the price or deadline. If the status reports
incomplete coverage, shorten the window or check the originals directly.

Alphonse keeps a private suggestion and its source dates in worker memory.
It offers no draft or household memory. Dismissal, restart, a settings reset,
a detected access change or new private Desktop context can clear it early.
Suggestions expire after 24 hours with cleanup at the next check. The same
issue can reappear. Schedule status retains coverage and usage. Codex can
use temporary files. OpenAI's retention and access rules apply separately.

## Release decision

[Suit's review](../agent-loop/evidence/plus-suit.md) remains an advisory
hold on live transfers. The owner requested the same subscription path as
interactive summaries with specific recurring consent. The option ships
off by default. Provider access, retention, personal CLI terms and Gmail
assessment questions remain unresolved. This release establishes neither
a legal determination nor an automatic deletion guarantee. There is no
automatic migration of count approvals or old Apple analysis approvals.

See the [behavior review](../agent-loop/evidence/plus-sensei.md) and
[Desktop review](../agent-loop/evidence/plus-critic.md). Rehearsals use
fictional households. To repeat the optional model exercise, use an existing
signed-in file profile, set CODEX_HOME explicitly because the fixture
isolates the home directory, set ALPHONSE_PLUS_DOJO_MODEL to the selected
model and run tests/test_dream_plus.py. Do not substitute private records.
