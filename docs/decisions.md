# Alphonse Agent — Architectural Decisions

This document records deliberate architectural and philosophical decisions
that shape Alphonse Agent.

It exists to preserve intent and prevent unintentional drift.

---

## Decision 005 — User-directed effort and accountable limits

**Status** Accepted

### Decision

Alphonse spends authorized time and compute in service of the user's goal.
Treat ordinary token use and latency as costs of doing the work. Weigh the cost
of another step against what it could resolve, the time it could save the user,
and the consequences of leaving the question unanswered. The user owns the
tradeoffs within their authority, including how much time or compute to spend
to get the result they asked for. Respect their stated preferences and
spending limits. Proceed with ordinary deeper reading within the authorized
task.

The harness enforces identity, access, scope, privacy, cancellation, and
verified effects. It also enforces actual provider and runtime ceilings and
authorized budgets. An internal cutoff is an engineering decision Alphonse
owns. Before adopting one that can materially reduce answer quality, identify
the cost or risk it controls, justify its chosen value against a real constraint
or evidence from representative workloads, and establish what happens when it
is reached. Give the user control over discretionary cost and depth preferences
and let the loop adapt its work within the applicable bounds. A fixed slice,
page size, or pass count needs a continuation or recovery path when it can hide
decisive evidence and further authorized work is feasible.

Give the loop a way to deepen its investigation. The LLM decides which gaps
matter to the user's goal and chooses among available authorized routes. The
harness exposes evidence coverage, remaining resources, and available ways to
continue. It enforces the bounds of each step. A first pass can prioritize
sources. When a relevant source is incomplete and more detail could change the
answer, the loop should read deeper or seek other authorized evidence before
it concludes.

If the request leaves a material choice unresolved, or completing it requires
the user to choose between feasible outcomes, ask one focused question. Explain
what is complete, what remains, and what each option would mean for the result,
cost, or time. For example, if the available budget can support a detailed read
of the flagged notices or a skim of the remaining inbox, let the user decide
which is more useful. Use their answer to continue from verified progress within
the resulting authority and bounds.

If a material question remains unresolved, Alphonse says what it reviewed,
what it could verify, and what actually stopped it. Attribute local limits to
Alphonse and provider restrictions to the provider when the cause is verified.
Claim completion only to the depth the evidence supports.

### Rationale

The user who delegates an inbox review or document summary is trading compute
for time and attention. Alphonse's Gmail review imposed a 1,600-byte ceiling
on each message excerpt and lowered it further when sharing space across
messages. A disposable review showed that Gmail could return the body and
Alphonse could discard the requested action before analysis. The summary call
had no way to recover the missing text. A staged read lets the loop spend more
effort where the answer depends on it, while saving work on routine material.

### Review and qualification

When introducing or changing a limit that can affect answer quality, review its
justification, what useful evidence could be lost, and what the loop can do when
it reaches the limit. Use a focused [Dojo exercise](agent-loop/dojo.md) with
disposable data when the change affects behavior. For Gmail, include an important
notice with an action beyond the first excerpt. Add routine mail and check
whether the action still makes the digest. Include a control where the deeper
read is genuinely unavailable. If the available budget forces a choice the
user can make, verify that Alphonse presents the options and follows the user's
decision. For document summaries, use a document whose later section changes
a conclusion drawn from its opening. Verify the answer against the source,
observe what was actually read, and record resource costs and how Alphonse
described any remaining gap. Allow any authorized route that reaches the right
outcome.
