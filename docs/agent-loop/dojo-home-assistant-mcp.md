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
