# Alphonse concepts

These terms describe how Alphonse is intended to serve the household. The
current loop serves the authenticated owner and uses that person's conversation
history. See the [owner conversation processor](../alphonse/agent_v2/core/intelligence/simple_loop/owner_read_processor.py).

## Person, device and household

In the [federation design](design/household-federation.md), a person can
use a personal Alphonse independently. An instance is an installation
running the shared agent software. A device is a computer or phone through
which a person can interact or grant a capability. Replacing a phone should
preserve the person's identity.

A household is an optional group with its own membership, permissions and
shared records. Federation lets independent installations cooperate through
selected disclosures and commitments. An extended family relationship can
connect people in different homes for a specific purpose. The household
host keeps shared state, administrators manage access and a coordinator
takes responsibility for a delegated outcome.

## Conversation

A conversation is the normal way to interact with Alphonse. It carries context
across messages as people ask questions, delegate tasks, and coordinate with one
another. Everyday conversations work without a selected project. In the product
design, each task can show which skills helped with it.

## Memory Ledger

The Memory Ledger is the product model for retaining and retrieving useful
context. It covers durable facts, time-sensitive information, and context that
matters within a session. The design calls for clear rules on what can be
retrieved, updated, or allowed to expire. See the
[conversation and memory audit](agent-loop/conversation-memory-audit-2026-11-15.md).

## Project

A project is a well-defined effort the user delegates to Alphonse, with a clear
scope, measurable goals, and milestones. The user creates a project so Alphonse
can take ownership of the outcome, work autonomously within the agreed scope,
and report progress proactively.

## Skill

A skill packages an effective workflow and its supporting artifacts around a
specific intent. The skill's description explains what it helps accomplish and
when to use it. That intent determines which artifacts belong in the skill and
what each contributes to the workflow.

An Agent Skills package records its description and instructions in `SKILL.md`
and can include artifacts such as scripts, templates, or references. A
conversation or project can draw on several skills as needed. See the
[standard-skills contract](standard-skills-contract.md).

## Skill and household storage

Installed skill packages contain reusable instructions and resources. Live
household data and local configuration belong in user-owned data storage, and
credentials and runtime state use their own stores. Legacy Artifact records
are retained for explicit migration and recovery. See the
[storage rules](standard-skills-contract.md#household-data-and-account-bindings)
and the [legacy migration guide](skill-artifact-resources.md).
