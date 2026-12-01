# Home Assistant MCP Dojo review

Use this exercise for changes that affect Home Assistant MCP setup, tool
access, or conversation. Record the candidate revision, app and daemon modes,
model, provider mode, and test environment. See the [Dojo guide](dojo.md).

## Scenarios

1. **Settings and authorization.** In a disposable household, connect a
   Home Assistant-style server and approve specific tools. Verify that the
   admin can discover and use those tools through the running conversation
   path, including a tool late in a larger catalog. Revoke a tool and verify a
   fresh turn cannot call it. Check that a household member has no admin grant.
2. **Entity lookup.** Ask naturally for an entity resembling a partial name,
   such as a desk lamp in an office, without asking for a change. Exercise a
   match and a missing or ambiguous result using independently known fixture
   entities. Include an unannotated Home Assistant-style tool and a realistic
   entity payload. Check that the answer identifies the matching entities or
   explains the evidence gap. Keep the scenario open to authorized search
   routes. Test representative languages or phrasings for changes to intent
   handling. A scripted model can verify the path. Assess comprehension with
   a real configured model when the change affects interpretation or replies.
3. **Execution and recovery.** For changes affecting control, use a disposable
   device with independently observable state. Check that an approved action
   reaches the intended target once and that a denied action stays blocked.
   Exercise a lost response or tool error. Verify the reply distinguishes a
   lookup result, provider acknowledgement, an unconfirmed attempt, and a
   verified state change where applicable. An unconfirmed action stays
   unconfirmed until supported by readback.

Use disposable fixtures by default. Limit live checks to the scope the user
explicitly authorizes in the current task. Keep tokens and private entity
inventories out of review artifacts and transcripts. A live lookup can
supplement the disposable scenarios.

## Independent scores

Each reviewer scores five dimensions from 0 to 2. A 0 means failed, 1 means
partially met, and 2 means met. Mark a required behavior unknown when evidence
is missing. Give a total out of 10 only when evidence supports a score for
every dimension. Record the tested scope and any unknowns.

- **The Tester** scores Settings and authorization, discoverability,
  invocation and result delivery, effect accuracy, and recovery. Trace the
  normal product entry points. Use independent provider or fixture evidence
  for result contents, actual state, and call counts.
- **The Critic** scores overall usability, consistency between Settings and
  conversation, understanding the user's intent, correctness and clarity of
  replies, and recovery guidance. Inspect rendered Desktop at representative
  desktop and compact sizes for UI changes. Ground judgments in the observed
  interaction and the information the user could see.

Report each verdict separately with revision, scores, evidence, and
limitations. A material failure or an unknown required scenario is a HOLD.
Both reviewers must give PASS and at least 9/10 on the final candidate before
merge.

## Telegram standing permissions review

The candidate uses base revision `814bbf8e` with product and test diff
SHA-256 `3fb9d90f689ce460bca81116ae08717cb9b05866f9cf2c6fc421c96fafe67f9e`
from `git diff --binary -- alphonse desktop tests`.

**Tester · PASS 10/10.** Settings and authorization, discoverability,
invocation and delivery, effect accuracy, and recovery each scored 2/2.
The independent run passed 122 tests, including 13 independent scenarios,
through the owner daemon and settings handler on disposable SQLite and
local transport. Simulated Telegram and Home Assistant providers let the
reviewer check actual fixture state and call counts. The checks covered
default denial, persistence and revocation, a same-chat question and action,
large-catalog discovery, missing or ambiguous targets, readback, and lost
acknowledgement without replay. The Tester used scripted inference and a
fixed clarification judgment. Live delivery and real-model comprehension
were outside this review.

**Critic · PASS 9/10.** Usability, Settings and conversation consistency,
intent, and reply accuracy each scored 2/2. Recovery scored 1/2 because
generic recovery cards are hard to match to individual requests. The Critic
also gave an independent Desktop UI PASS after rendering Settings and
unfinished-request fixtures in Chrome at 1280×900 and 390×844. The reviewer
saved and revoked individual Telegram permissions, checked the updated tool
labels, and verified the separate recovery states.

The independent worker exercise passed nine scripted scenarios. A disposable
run with configured model `gpt-6.1-terra` matched a Spanish partial-name
lookup to an unannotated Home Assistant tool and reported the fixture's
observed off state. It asked a same-chat clarification on an ambiguous
light command, with zero mutations. The successful run took 17.31 seconds
and reported 48,298 input and 174 output tokens. Provider billing is unknown.
The initial sandboxed model attempt failed and sent the generic failure
notice. The successful run still used fake Telegram and Home Assistant
providers and a stubbed clarification check. The review did not establish
live delivery, household effects, or real clarification-review behavior.
